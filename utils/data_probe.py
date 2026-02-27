import re
import subprocess
import sys
import tempfile
import os
import shutil
import textwrap


SECTION_ORDER = [
    "IMPORTS",
    "DATA_LOADING",
    "FEATURE_ENGINEERING",
    "DATA_SPLITTING",
    "SCALING",
    "ALGORITHM_SELECTION",
    "HYPERPARAMETERS",
    "MODEL_TRAINING",
]

PROBE_SNIPPET = """
import traceback as _tb

def _probe_state(section_name):
    report = {"section": section_name}
    for var_name, var in [("X", X if "X" in dir() else None), ("y", y if "y" in dir() else None),
                          ("X_train", X_train if "X_train" in dir() else None),
                          ("X_test", X_test if "X_test" in dir() else None)]:
        try:
            if var is not None:
                import numpy as np
                import pandas as pd
                report[var_name] = {
                    "type": type(var).__name__,
                    "shape": list(var.shape) if hasattr(var, "shape") else len(var),
                    "columns": list(var.columns) if hasattr(var, "columns") else "n/a (numpy array)",
                    "dtype": str(var.dtype) if hasattr(var, "dtype") else "mixed"
                }
        except Exception as e:
            report[var_name] = f"error reading: {e}"
    return report
"""


def extract_sections(code: str) -> dict:
    """Extract named sections from code using === SECTION_START === markers."""
    sections = {}
    for section in SECTION_ORDER:
        pattern = rf'# === {section}_START ===\n(.*?)\n# === {section}_END ==='
        match = re.search(pattern, code, re.DOTALL)
        if match:
            sections[section] = match.group(1).strip()
    return sections


def build_probe_script(sections: dict, data_path: str) -> str:
    """Build a script that runs sections sequentially and probes state after each."""
    data_path_escaped = data_path.replace("\\", "/")

    lines = []
    lines.append("import pandas as pd")
    lines.append("import numpy as np")
    lines.append("import json")
    lines.append("import traceback")
    lines.append("")
    lines.append("_probe_results = []")
    lines.append("")

    # Inject probe function
    lines.append(textwrap.dedent("""
def _probe_state(section_name):
    import traceback
    report = {"section": section_name, "status": "ok"}
    for var_name in ["X", "y", "X_train", "X_test", "y_train", "y_test", "data"]:
        try:
            var = eval(var_name)
            if var is not None:
                info = {"type": type(var).__name__}
                if hasattr(var, "shape"):
                    info["shape"] = list(var.shape)
                if hasattr(var, "columns"):
                    info["columns"] = list(var.columns)
                else:
                    info["columns"] = "n/a (not a DataFrame)"
                if hasattr(var, "dtype"):
                    info["dtype"] = str(var.dtype)
                report[var_name] = info
        except NameError:
            pass
        except Exception as e:
            report[var_name] = f"error: {e}"
    return report
"""))


    for section_name in SECTION_ORDER:
        if section_name not in sections:
            continue

        section_code = sections[section_name]

        # Substitute any read_csv path with data.csv (the file copied to temp_dir)
        section_code = re.sub(
            r"pd\.read_csv\s*\(\s*['\"][^'\"]*['\"]",
            "pd.read_csv('data.csv'",
            section_code
        )

        # Stop probing at PREDICTION — we don't need to run evaluation
        if section_name == "PREDICTION":
            break

        lines.append(f"# --- SECTION: {section_name} ---")
        lines.append(f"try:")
        for line in section_code.split("\n"):
            lines.append(f"    {line}")
        lines.append(f"    _probe_results.append(_probe_state('{section_name}'))")
        lines.append(f"except Exception as _e:")
        lines.append(f"    _probe_results.append({{")
        lines.append(f"        'section': '{section_name}',")
        lines.append(f"        'status': 'CRASHED',")
        lines.append(f"        'error': str(_e),")
        lines.append(f"        'traceback': traceback.format_exc()")
        lines.append(f"    }})")
        lines.append(f"    print(json.dumps(_probe_results, indent=2))")
        lines.append(f"    exit(0)")
        lines.append("")

    lines.append("print(json.dumps(_probe_results, indent=2))")

    return "\n".join(lines)


def run_data_probe(code: str, data_file_path: str) -> str:
    """
    Run section-by-section data probe on the given code.
    Returns a human-readable report of data state after each section.
    """
    sections = extract_sections(code)

    if not sections:
        return "No sections found in code — cannot probe."

    probe_script = build_probe_script(sections, data_file_path)

    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            # Copy data file
            data_dest = os.path.join(temp_dir, "data.csv")
            shutil.copy2(data_file_path, data_dest)

            # Write probe script
            script_path = os.path.join(temp_dir, "probe.py")
            with open(script_path, "w", encoding="utf-8") as f:
                f.write(probe_script)

            result = subprocess.run(
                [sys.executable, script_path],
                cwd=temp_dir,
                capture_output=True,
                text=True,
                timeout=60
            )

            output = result.stdout.strip()
            stderr = result.stderr.strip()

            if not output:
                return f"Probe produced no output.\nSTDERR: {stderr[:500]}"

            try:
                probe_results = __import__('json').loads(output)
                return format_probe_report(probe_results)
            except Exception:
                return f"Could not parse probe output:\n{output[:1000]}"

    except subprocess.TimeoutExpired:
        return "Probe timed out after 60 seconds."
    except Exception as e:
        return f"Probe failed: {e}"


def format_probe_report(probe_results: list) -> str:
    """Format probe results into readable report for debugger LLM."""
    lines = ["=== DATA PROBE REPORT ===", ""]

    for result in probe_results:
        section = result.get("section", "unknown")
        status = result.get("status", "ok")

        if status == "CRASHED":
            lines.append(f"[{section}] CRASHED")
            lines.append(f"  Error: {result.get('error', '')}")
            tb = result.get("traceback", "")
            if tb:
                # Show last 3 lines of traceback
                tb_lines = [l for l in tb.strip().split("\n") if l.strip()]
                lines.append(f"  Traceback: {' | '.join(tb_lines[-3:])}")
            lines.append("")
            lines.append("  Probe stopped here — fix this section first.")
            break
        else:
            lines.append(f"[{section}] OK")
            for var_name in ["data", "X", "y", "X_train", "X_test", "y_train", "y_test"]:
                if var_name in result:
                    info = result[var_name]
                    if isinstance(info, dict):
                        shape = info.get("shape", "?")
                        typ = info.get("type", "?")
                        cols = info.get("columns", "?")
                        if isinstance(cols, list) and len(cols) > 8:
                            cols = cols[:8] + [f"... +{len(cols)-8} more"]
                        lines.append(f"  {var_name}: type={typ}, shape={shape}, columns={cols}")
                    else:
                        lines.append(f"  {var_name}: {info}")
            lines.append("")

    lines.append("=== END PROBE REPORT ===")
    return "\n".join(lines)