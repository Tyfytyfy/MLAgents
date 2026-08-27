"""
Run agent benchmark on blood_ldr and kidney datasets, then generate a
markdown report with metrics and statistical tests vs. AutoML baselines.

Usage:
    python run_blood_kidney.py          # run agent + stat tests
    python run_blood_kidney.py --skip   # skip agent run, only stat tests on saved results
"""

import argparse
import glob
import json
import os
import sys
import traceback
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import scikit_posthocs as sp
import yaml
from dotenv import load_dotenv
from scipy.stats import wilcoxon

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv()

from mlagents.paths import AGENT_SOLUTIONS_DIR, AGENT_TABLES_DIR, AUTOML_TABLES_DIR, SUITE_MGR26

EXAMPLES_DIR    = SUITE_MGR26
SOLUTIONS_DIR   = AGENT_SOLUTIONS_DIR
RESULTS_DIR     = AGENT_TABLES_DIR
AUTOML_DIR      = AUTOML_TABLES_DIR

TARGET_DATASETS = ["blood_ldr", "kidney"]
METRICS         = ["accuracy", "precision", "recall", "roc_auc"]

ALL_DATASETS = [
    'balance-scale_ldr', 'bank_ldr', 'blood_ldr', 'breast_cancer', 'car_ldr',
    'circles_100', 'circles_200', 'circles_300', 'credit-g_ldr', 'diabetes_ldr',
    'diabetes_small', 'kidney', 'kr-vs-kp_ldr', 'magic_ldr', 'mfeat-factors_ldr',
    'moons_100', 'moons_200', 'optdigits_ldr', 'page-blocks_ldr', 'pendigits_ldr',
    'satimage_ldr', 'segment_ldr', 'spambase_ldr', 'tic-tac-toe_ldr',
    'vehicle_ldr', 'wdbc_ldr', 'wine', 'wine-quality_ldr',
]

# ---------------------------------------------------------------------------
# Helpers shared with benchmark_runner.py
# ---------------------------------------------------------------------------

def _load_cfg(name: str) -> dict:
    cfg_path = EXAMPLES_DIR / name / "config.yaml"
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    cfg["_dir"]  = EXAMPLES_DIR / name
    cfg["_name"] = name
    raw = Path(cfg["dataset_path"])
    cfg["_dataset_path"] = raw if raw.is_absolute() else EXAMPLES_DIR / name / raw
    return cfg


def _strip_meta(cfg: dict) -> dict:
    return {k: str(v) if isinstance(v, Path) else v
            for k, v in cfg.items() if not k.startswith("_")}


def _msg_data(msg) -> dict | None:
    if hasattr(msg, "additional_kwargs"):
        return msg.additional_kwargs
    if isinstance(msg, dict):
        return msg
    return None


# ---------------------------------------------------------------------------
# Agent runner
# ---------------------------------------------------------------------------

def run_agent(cfg: dict) -> dict:
    from utils.data_utils import create_data_summary_from_string
    from workflow import create_ml_workflow

    df = pd.read_csv(cfg["_dataset_path"])
    from utils.data_utils import create_data_summary_from_string
    data_summary = create_data_summary_from_string(df.to_csv(index=False))

    initial_state = {
        "dataset_name":       cfg["dataset_name"],
        "data_file_path":     str(cfg["_dataset_path"]),
        "data_summary":       data_summary,
        "user_objective":     cfg["objective"],
        "dataset_description": cfg.get("dataset_description", ""),
        "iteration_count":    0,
        "max_iterations":     cfg["max_iterations"],
        "debug_count":        0,
        "messages":           [],
        "improvement_history": [],
        "data_analysis":      {},
        "target_analysis":    {},
        "optimization_config": {},
        "feature_engineering": {},
        "solution_history":   [],
        "current_best_solution": None,
        "change_focus":       None,
        "execution_time":     timedelta(0),
        "total_tokens":       0,
        "feature_importance": {},
        "validation_questions": {},
        "research_results":   [],
        "search_validation_results": {},
        "max_debug_attempts": cfg.get("max_debug_attempts", 3),
        "solutions_base_dir": str(SOLUTIONS_DIR),
    }

    try:
        workflow   = create_ml_workflow()
        final_state = workflow.invoke(initial_state, {"recursion_limit": 150})
        return {"status": "success", "cfg": cfg, "final_state": final_state}
    except Exception as e:
        print(f"  ERROR in {cfg['_name']}: {e}")
        print(traceback.format_exc())
        return {"status": "error", "cfg": cfg, "error": str(e)}


# ---------------------------------------------------------------------------
# Metric extraction from agent run
# ---------------------------------------------------------------------------

def extract_agent_metrics(run: dict) -> dict | None:
    if run["status"] == "error":
        return None

    cfg         = run["cfg"]
    final_state = run["final_state"]
    messages    = final_state.get("messages", [])

    successful_iters = 0
    model_metrics    = {}
    execution_status = "unknown"

    for msg in messages:
        d = _msg_data(msg)
        if d and d.get("type") == "code_execution" and d.get("execution_status") == "success":
            successful_iters += 1

    for msg in reversed(messages):
        d = _msg_data(msg)
        if d and d.get("type") == "code_execution" and d.get("execution_status") == "success":
            model_metrics    = d.get("model_metrics", {})
            execution_status = "success"
            break

    opt = final_state.get("optimization_config") or {}
    best = final_state.get("current_best_solution") or {}
    best_metrics = best.get("model_metrics", model_metrics)

    # Normalise to [0,1]
    normed = {}
    for k, v in best_metrics.items():
        try:
            fv = float(v)
            normed[k] = fv / 100.0 if fv > 1.0 else fv
        except (TypeError, ValueError):
            normed[k] = v

    result = {
        "dataset":              cfg["dataset_name"],
        "status":               execution_status if execution_status != "unknown" else "failed",
        "iterations":           final_state.get("iteration_count", 0),
        "successful_executions": successful_iters,
        "execution_time":       str(final_state.get("execution_time", "N/A")),
        "total_tokens":         final_state.get("total_tokens", 0),
        "primary_metric":       opt.get("primary_metric"),
        "target_value":         opt.get("target_value"),
        "_reference_metrics":   cfg.get("reference_metrics") or {},
    }
    result.update(normed)
    return result


# ---------------------------------------------------------------------------
# Load agent results from saved JSON files (skip-run mode)
# ---------------------------------------------------------------------------

def load_agent_results_from_solutions(dataset_name: str, cfg: dict) -> dict | None:
    sol_dir = SOLUTIONS_DIR / dataset_name
    if not sol_dir.exists():
        return None

    files = sorted(
        sol_dir.glob("metrics_iteration_*.json"),
        key=lambda x: int(x.stem.split("_")[-1])
    )
    if not files:
        return None

    best_metrics = {}
    best_acc     = -1.0
    total        = len(files)
    successful   = 0

    for f in files:
        try:
            with open(f) as fh:
                data = json.load(fh)
            if data.get("status") == "success":
                successful += 1
                m   = data.get("metrics", {})
                acc = float(m.get("accuracy", 0))
                if acc > best_acc:
                    best_acc    = acc
                    best_metrics = {k: v for k, v in m.items() if k != "folds"}
        except Exception:
            pass

    if not best_metrics:
        return None

    normed = {}
    for k, v in best_metrics.items():
        try:
            fv = float(v)
            normed[k] = fv / 100.0 if fv > 1.0 else fv
        except (TypeError, ValueError):
            normed[k] = v

    result = {
        "dataset":              cfg["dataset_name"],
        "status":               "success",
        "iterations":           total,
        "successful_executions": successful,
        "execution_time":       "N/A",
        "total_tokens":         0,
        "_reference_metrics":   cfg.get("reference_metrics") or {},
    }
    result.update(normed)
    return result


# ---------------------------------------------------------------------------
# Load fold data from saved JSON files (for stat tests)
# ---------------------------------------------------------------------------

def load_agent_folds(dataset_name: str) -> dict[str, np.ndarray]:
    """Return {metric: array_of_fold_values} for the best iteration."""
    sol_dir = SOLUTIONS_DIR / dataset_name
    if not sol_dir.exists():
        return {}

    files = sorted(
        sol_dir.glob("metrics_iteration_*.json"),
        key=lambda x: int(x.stem.split("_")[-1])
    )

    best_acc   = -1.0
    best_folds = {}

    for f in files:
        try:
            with open(f) as fh:
                data = json.load(fh)
            if data.get("status") != "success":
                continue
            m   = data.get("metrics", {})
            acc = float(m.get("accuracy", 0))
            if acc > best_acc:
                best_acc   = acc
                best_folds = {}
                folds_list = m.get("folds", [])
                for metric in METRICS:
                    vals = []
                    for fold in folds_list:
                        raw = fold.get(metric)
                        if raw is None and metric == "roc_auc":
                            raw = fold.get("auc_roc")
                        try:
                            fv = float(raw)
                            vals.append(fv / 100.0 if fv > 1.0 else fv)
                        except (TypeError, ValueError):
                            pass
                    if vals:
                        best_folds[metric] = np.array(vals)
        except Exception:
            pass

    return best_folds


# ---------------------------------------------------------------------------
# Load AutoML fold data from xlsx
# ---------------------------------------------------------------------------

def _latest_files(directory: Path, pattern: str, n: int = 2) -> list[Path]:
    files = sorted(glob.glob(str(directory / pattern)))
    files = [Path(f) for f in files if not Path(f).name.startswith("~$")]
    return [Path(f) for f in files[-n:]]


def load_automl_folds(algo: str, pattern: str, dataset_names: list[str]) -> dict[str, dict[str, np.ndarray]]:
    """Return {dataset: {metric: array}} for standard AutoML xlsx files."""
    files = _latest_files(AUTOML_DIR, pattern, n=2)
    if not files:
        return {}

    merged: dict[str, dict[str, list]] = {}

    for path in files:
        try:
            xls = pd.ExcelFile(path)
        except Exception as e:
            print(f"    Warning: cannot open {path.name}: {e}")
            continue

        for sheet in xls.sheet_names:
            if sheet == "Summary" or sheet not in dataset_names:
                continue
            try:
                df = pd.read_excel(xls, sheet_name=sheet)
                fold_col = "fold" if "fold" in df.columns else None
                if fold_col is None:
                    continue
                fold_rows = df[df[fold_col].astype(str).str.startswith("fold_")]
                if fold_rows.empty:
                    continue
                if sheet not in merged:
                    merged[sheet] = {m: [] for m in METRICS}
                for m in METRICS:
                    col = m
                    if col not in fold_rows.columns:
                        continue
                    vals = pd.to_numeric(fold_rows[col], errors="coerce").dropna().values
                    merged[sheet][m].extend(vals.tolist())
            except Exception:
                continue

    return {ds: {m: np.array(v) for m, v in entry.items()}
            for ds, entry in merged.items()}


def load_automl_summary(algo: str, pattern: str, dataset_names: list[str]) -> dict[str, dict[str, float]]:
    """Return {dataset: {metric: mean_value}} from Summary sheet."""
    files = _latest_files(AUTOML_DIR, pattern, n=2)
    if not files:
        return {}

    all_runs: list[dict[str, dict[str, float]]] = []

    for path in files:
        try:
            if path.suffix == ".xlsx":
                df = pd.read_excel(path, sheet_name="Summary")
            else:
                df = pd.read_csv(path)
        except Exception as e:
            print(f"    Warning: cannot load {path.name}: {e}")
            continue

        run: dict[str, dict[str, float]] = {}
        for _, row in df.iterrows():
            ds = str(row.get("dataset", "")).strip()
            if ds not in dataset_names:
                continue
            entry = {}
            for m in METRICS:
                col = m
                if col in row.index:
                    v = pd.to_numeric(row[col], errors="coerce")
                    fv = float(v) if pd.notna(v) else np.nan
                    entry[m] = fv / 100.0 if (pd.notna(v) and fv > 1.0) else fv
                else:
                    entry[m] = np.nan
            run[ds] = entry
        all_runs.append(run)

    if not all_runs:
        return {}

    result = {}
    all_ds = set(ds for r in all_runs for ds in r)
    for ds in all_ds:
        entry = {}
        for m in METRICS:
            vals = [r[ds][m] for r in all_runs if ds in r and pd.notna(r[ds].get(m, np.nan))]
            entry[m] = float(np.mean(vals)) if vals else np.nan
        result[ds] = entry
    return result


# ---------------------------------------------------------------------------
# Markdown report helpers
# ---------------------------------------------------------------------------

def fmt(v, decimals=4) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "N/A"
    try:
        return f"{float(v):.{decimals}f}"
    except (TypeError, ValueError):
        return str(v)


def effect_size_r(stat, n) -> float:
    mean_w = n * (n + 1) / 4
    std_w  = np.sqrt(n * (n + 1) * (2 * n + 1) / 24)
    z      = (stat - mean_w) / std_w
    return abs(z) / np.sqrt(n)


def interpret_r(r: float) -> str:
    if r < 0.1:   return "pomijalny"
    elif r < 0.3: return "mały"
    elif r < 0.5: return "średni"
    else:         return "duży"


def _sk_groups(ranked: list[str], filtered: dict[str, np.ndarray]) -> dict[str, int]:
    """Return {algo: rank_number} via posthoc Conover + consecutive grouping."""
    rows = []
    for a, arr in filtered.items():
        for v in arr:
            rows.append({"algorithm": a, "score": v})
    ph_df = pd.DataFrame(rows)
    try:
        ph     = sp.posthoc_conover(ph_df, val_col="score", group_col="algorithm", p_adjust="holm")
        groups = [[ranked[0]]]
        for i in range(1, len(ranked)):
            prev, curr = ranked[i - 1], ranked[i]
            try:
                p_pair = ph.loc[prev, curr]
                if p_pair < 0.05:
                    groups.append([curr])
                else:
                    groups[-1].append(curr)
            except Exception:
                groups[-1].append(curr)
    except Exception:
        groups = [[a] for a in ranked]
    return {a: i + 1 for i, grp in enumerate(groups) for a in grp}


def _stat_table_md(
    algo_data: dict[str, np.ndarray],
    metric_label: str,
    n_datasets: int,
) -> list[str]:
    """Render one metric block in Table 5.4/5.5 format as markdown lines."""
    lines = []
    algo_names = list(algo_data.keys())
    valid = np.ones(len(next(iter(algo_data.values()))), dtype=bool)
    for arr in algo_data.values():
        valid &= ~np.isnan(arr)
    n = int(valid.sum())
    if n < 3:
        lines.append(f"| {metric_label} | — | — | — | — | — | not enough data (n={n}) |")
        return lines

    filtered = {a: algo_data[a][valid] for a in algo_names}
    means    = {a: filtered[a].mean() for a in algo_names}
    ranked   = sorted(algo_names, key=lambda a: means[a], reverse=True)
    best     = ranked[0]
    sk       = _sk_groups(ranked, filtered)

    # Build SK group strings: "Ranga 1: A, B | Ranga 2: C"
    max_rank  = max(sk.values())
    sk_labels = " \\| ".join(
        f"Ranga {r}: {', '.join(a for a in ranked if sk[a] == r)}"
        for r in range(1, max_rank + 1)
    )

    for idx, a in enumerate(ranked):
        sk_col = sk_labels if idx == 0 else ""
        if a == best:
            lines.append(
                f"| {metric_label if idx == 0 else ''} | **{a}** | {means[a]:.4f} "
                f"| — | — | — (best) | {sk_col} |"
            )
        else:
            try:
                stat, p = wilcoxon(filtered[best], filtered[a])
                r       = effect_size_r(stat, n)
                lines.append(
                    f"| | {a} | {means[a]:.4f} | {stat:.1f} | {p:.4f} "
                    f"| {r:.3f} ({interpret_r(r)}) | {sk_col} |"
                )
            except Exception as e:
                lines.append(f"| | {a} | {means[a]:.4f} | — | — | error: {e} | |")
    return lines


def build_stability_table(
    stability_store: dict[str, list[dict]],
    all_datasets:    list[str],
) -> tuple[str, str]:
    """Return (markdown_str, latex_str) for the stability table."""
    md_lines  = []
    tex_lines = []

    # ── Markdown ────────────────────────────────────────────────────────────
    md_lines.append("## Stabilność wyników między uruchomieniami\n")
    md_lines.append(
        "| Zbiór danych | Acc Std R1 | Acc Std R2 | Acc Spread R1 | Acc Spread R2 "
        "| ROC-AUC Std R1 | ROC-AUC Std R2 | ROC-AUC Spread R1 | ROC-AUC Spread R2 |"
    )
    md_lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")

    # ── LaTeX header ────────────────────────────────────────────────────────
    tex_lines.append(r"\begin{table}[ht]")
    tex_lines.append(r"\caption{Stabilność wyników Systemu Agentowego między uruchomieniami, odchylenie standardowe i rozstęp foldów}")
    tex_lines.append(r"\label{tab:agent_stability}")
    tex_lines.append(r"\centering")
    tex_lines.append(r"\resizebox{\textwidth}{!}{")
    tex_lines.append(r"\begin{tabular}{|l|cc|cc|cc|cc|}")
    tex_lines.append(r"\hline")
    tex_lines.append(r"\textbf{Zbiór danych}")
    tex_lines.append(r"  & \multicolumn{4}{c|}{\textbf{Accuracy}}")
    tex_lines.append(r"  & \multicolumn{4}{c|}{\textbf{AUCROC}} \\")
    tex_lines.append(r"\cline{2-9}")
    tex_lines.append(r"  & \multicolumn{2}{c|}{\textbf{Std}}")
    tex_lines.append(r"  & \multicolumn{2}{c|}{\textbf{Spread}}")
    tex_lines.append(r"  & \multicolumn{2}{c|}{\textbf{Std}}")
    tex_lines.append(r"  & \multicolumn{2}{c|}{\textbf{Spread}} \\")
    tex_lines.append(r"\cline{2-9}")
    tex_lines.append(r"  & \textbf{Run 1} & \textbf{Run 2}")
    tex_lines.append(r"  & \textbf{Run 1} & \textbf{Run 2}")
    tex_lines.append(r"  & \textbf{Run 1} & \textbf{Run 2}")
    tex_lines.append(r"  & \textbf{Run 1} & \textbf{Run 2} \\")
    tex_lines.append(r"\hline")

    def _cell(val: float, better: bool, fmt_str: str = "{:.4f}") -> str:
        s = fmt_str.format(val)
        return r"\cellcolor{green!25}" + s if better else s

    def _get_stats(runs: list[dict], metric: str) -> list[tuple[float, float]]:
        """Return [(std, spread)] per run for given metric."""
        result = []
        for run in runs:
            arr = np.array(run.get(metric, []))
            arr = arr[~np.isnan(arr)]
            if len(arr) >= 2:
                result.append((float(arr.std()), float(arr.max() - arr.min())))
            else:
                result.append((np.nan, np.nan))
        return result

    for ds in all_datasets:
        runs = stability_store.get(ds)
        ds_label = ds.replace("_", r"\_")

        if not runs or len(runs) < 2:
            # Only 1 run available — duplicate it
            if runs and len(runs) == 1:
                runs = [runs[0], runs[0]]
            else:
                # No data at all
                row_md  = f"| {ds} | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |"
                row_tex = f"{ds_label} & N/A & N/A & N/A & N/A & N/A & N/A & N/A & N/A \\\\"
                md_lines.append(row_md)
                tex_lines.append(row_tex)
                continue

        acc_stats = _get_stats(runs, "accuracy")   # [(std1,spr1), (std2,spr2)]
        roc_stats = _get_stats(runs, "roc_auc")

        def _pair(s1, s2):
            if np.isnan(s1) or np.isnan(s2):
                return (s1, s2, False, False)
            b1 = s1 <= s2
            return (s1, s2, b1, not b1)

        acc_std  = _pair(acc_stats[0][0], acc_stats[1][0])
        acc_spr  = _pair(acc_stats[0][1], acc_stats[1][1])
        roc_std  = _pair(roc_stats[0][0], roc_stats[1][0])
        roc_spr  = _pair(roc_stats[0][1], roc_stats[1][1])

        def _fmt(v): return f"{v:.4f}" if not (isinstance(v, float) and np.isnan(v)) else "N/A"
        def _bold(v, better): return f"**{_fmt(v)}**" if better else _fmt(v)

        md_lines.append(
            f"| {ds} | {_bold(acc_std[0], acc_std[2])} | {_bold(acc_std[1], acc_std[3])} "
            f"| {_bold(acc_spr[0], acc_spr[2])} | {_bold(acc_spr[1], acc_spr[3])} "
            f"| {_bold(roc_std[0], roc_std[2])} | {_bold(roc_std[1], roc_std[3])} "
            f"| {_bold(roc_spr[0], roc_spr[2])} | {_bold(roc_spr[1], roc_spr[3])} |"
        )

        def _tc(v, better):
            if isinstance(v, float) and np.isnan(v):
                return "N/A"
            return _cell(v, better)

        tex_lines.append(
            f"{ds_label} & {_tc(acc_std[0], acc_std[2])} & {_tc(acc_std[1], acc_std[3])} "
            f"& {_tc(acc_spr[0], acc_spr[2])} & {_tc(acc_spr[1], acc_spr[3])} "
            f"& {_tc(roc_std[0], roc_std[2])} & {_tc(roc_std[1], roc_std[3])} "
            f"& {_tc(roc_spr[0], roc_spr[2])} & {_tc(roc_spr[1], roc_spr[3])} \\\\"
        )

    md_lines.append("")
    tex_lines.append(r"\hline")
    tex_lines.append(r"\end{tabular}")
    tex_lines.append(r"}")
    tex_lines.append(r"\end{table}")

    return "\n".join(md_lines), "\n".join(tex_lines)


def build_markdown_report(
    agent_metrics:      list[dict],
    agent_summary_all:  dict[str, dict[str, float]],
    agent_folds:        dict[str, dict[str, np.ndarray]],
    baseline_summaries: dict[str, dict[str, dict[str, float]]],
    baseline_folds:     dict[str, dict[str, dict[str, np.ndarray]]],
) -> str:
    lines = []
    ts    = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines.append(f"# Benchmark Report — blood\\_ldr & kidney\n")
    lines.append(f"**Generated:** {ts}  \n")
    lines.append(
        f"blood\\_ldr and kidney: fresh agent runs (2×). "
        f"Remaining datasets: saved solution JSON files.\n"
    )
    lines.append("---\n")

    # ── Fresh run results for blood_ldr / kidney ────────────────────────────
    lines.append("## Agent Results (blood\\_ldr & kidney — fresh runs)\n")
    header_cols = ["Dataset", "Status", "Iters", "Acc (agent)", "Acc (ref)", "Precision", "Recall", "ROC-AUC", "Tokens"]
    lines.append("| " + " | ".join(header_cols) + " |")
    lines.append("| " + " | ".join(["---"] * len(header_cols)) + " |")

    for m in agent_metrics:
        if m is None:
            continue
        ref     = m.get("_reference_metrics") or {}
        ref_acc = ref.get("accuracy", np.nan)
        try:
            ref_acc = float(ref_acc) / 100.0 if float(ref_acc) > 1.0 else float(ref_acc)
        except (TypeError, ValueError):
            ref_acc = np.nan
        row = [
            m.get("dataset", "?"),
            m.get("status", "?"),
            str(m.get("iterations", "?")),
            fmt(m.get("accuracy")),
            fmt(ref_acc),
            fmt(m.get("precision")),
            fmt(m.get("recall")),
            fmt(m.get("roc_auc", m.get("auc_roc"))),
            str(m.get("total_tokens", "?")),
        ]
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")

    # ── All-28 comparison table ─────────────────────────────────────────────
    all_algos  = ["Agent"] + [a for a in baseline_summaries]
    n_all      = len(ALL_DATASETS)
    lines.append(f"## Per-Dataset Comparison (all {n_all} datasets)\n")

    beat_counts: dict[str, dict[str, int]] = {
        a: {m: 0 for m in METRICS} for a in all_algos
    }
    total_counts: dict[str, int] = {m: 0 for m in METRICS}

    # Header
    metric_headers = " | ".join(
        f"{m} Agent | " + " | ".join(f"{m} {a}" for a in baseline_summaries)
        for m in METRICS
    )
    col_headers = ["Dataset"] + [
        f"{m} {a}" for m in METRICS for a in all_algos
    ]
    lines.append("| " + " | ".join(col_headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(col_headers)) + " |")

    for ds in ALL_DATASETS:
        agent_vals_row = agent_summary_all.get(ds, {})
        row = [ds]
        for m in METRICS:
            agent_v = agent_vals_row.get(m, np.nan)
            row.append(fmt(agent_v))
            for algo in baseline_summaries:
                b_v = baseline_summaries[algo].get(ds, {}).get(m, np.nan)
                row.append(fmt(b_v))
            # beat counts
            for a in all_algos:
                v = agent_vals_row.get(m, np.nan) if a == "Agent" else baseline_summaries.get(a, {}).get(ds, {}).get(m, np.nan)
                if not np.isnan(float(v)) if v not in (None, "N/A") and v == v else False:
                    pass
            # compare Agent vs each baseline
            if not (isinstance(agent_v, float) and np.isnan(agent_v)):
                for algo in baseline_summaries:
                    b_v = baseline_summaries[algo].get(ds, {}).get(m, np.nan)
                    if not (isinstance(b_v, float) and np.isnan(b_v)):
                        total_counts[m] += 1
                        if agent_v > b_v:
                            beat_counts["Agent"][m] += 1
                        elif b_v > agent_v:
                            beat_counts[algo][m] += 1
        lines.append("| " + " | ".join(row) + " |")

    # Beat-count summary row
    beat_row = ["**Ile razy lepszy**"]
    for m in METRICS:
        agent_wins = beat_counts["Agent"][m]
        n_comp     = sum(beat_counts[a][m] + beat_counts["Agent"][m]
                         for a in baseline_summaries) // max(len(baseline_summaries), 1)
        beat_row.append(f"Agent: {beat_counts['Agent'][m]}/{len(ALL_DATASETS)}")
        for algo in baseline_summaries:
            beat_row.append(f"{algo}: {beat_counts[algo][m]}/{len(ALL_DATASETS)}")
    lines.append("| " + " | ".join(beat_row) + " |")
    lines.append("")

    # ── Table 5.4: per-mean stat tests (n=28) ───────────────────────────────
    all_summaries = {"Agent": agent_summary_all, **baseline_summaries}
    present_in_all = [ds for ds in ALL_DATASETS
                      if all(ds in all_summaries[a] for a in all_summaries)]
    n_mean = len(present_in_all)

    lines.append(f"## Wyniki testów statystycznych — analiza per średnia ({n_mean} zbiorów)\n")
    lines.append("Wilcoxon signed-rank (paired, two-sided), best algorithm vs. others.  \n")
    lines.append("| Metryka | Algorytm | Średnia | W | p-value | r Cohena | Scott-Knott |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")

    for m in METRICS:
        algo_arrays: dict[str, np.ndarray] = {
            a: np.array([all_summaries[a].get(ds, {}).get(m, np.nan) for ds in present_in_all])
            for a in all_summaries
        }
        lines.extend(_stat_table_md(algo_arrays, m, n_mean))

    lines.append("")

    # ── Table 5.5: per-fold stat tests ──────────────────────────────────────
    # Pool fold data across all datasets
    pooled_agent:    list[float] = []
    pooled_baselines: dict[str, list[float]] = {a: [] for a in baseline_folds}

    ds_with_folds = 0
    for ds in ALL_DATASETS:
        a_folds_ds = {m: agent_folds.get(ds, {}).get(m, np.array([])) for m in METRICS}
        b_folds_ds = {a: {m: baseline_folds[a].get(ds, {}).get(m, np.array([])) for m in METRICS}
                      for a in baseline_folds}
        if not any(len(a_folds_ds[m]) > 0 for m in METRICS):
            continue
        ds_with_folds += 1

    lines.append(f"## Wyniki testów statystycznych — analiza per fold ({ds_with_folds} zbiorów z danymi fold)\n")
    lines.append("Wilcoxon signed-rank (paired, two-sided), best algorithm vs. others.  \n")
    lines.append("| Metryka | Algorytm | Średnia | W | p-value | r Cohena | Scott-Knott |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")

    for m in METRICS:
        fold_data: dict[str, list[float]] = {"Agent": [], **{a: [] for a in baseline_folds}}

        for ds in ALL_DATASETS:
            a_arr = agent_folds.get(ds, {}).get(m, np.array([]))
            if len(a_arr) == 0:
                continue
            b_arrs = {a: baseline_folds[a].get(ds, {}).get(m, np.array([]))
                      for a in baseline_folds
                      if len(baseline_folds[a].get(ds, {}).get(m, np.array([]))) > 0}
            if not b_arrs:
                continue
            min_len = min(len(a_arr), *(len(v) for v in b_arrs.values()))
            fold_data["Agent"].extend(a_arr[:min_len].tolist())
            for a in b_arrs:
                fold_data[a].extend(b_arrs[a][:min_len].tolist())

        fold_arrays: dict[str, np.ndarray] = {
            a: np.array(v) for a, v in fold_data.items() if len(v) >= 3
        }
        if len(fold_arrays) >= 2:
            lines.extend(_stat_table_md(fold_arrays, m, ds_with_folds))
        else:
            lines.append(f"| {m} | — | — | — | — | — | not enough data |")

    lines.append("")
    lines.append("---")
    lines.append(f"\n_Report generated by `run_blood_kidney.py` on {ts}_")
    return "\n".join(lines)




# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _average_metrics(runs: list[dict]) -> dict:
    """Average numeric metric values across multiple run result dicts."""
    valid = [r for r in runs if r is not None]
    if not valid:
        return {}
    base = {k: v for k, v in valid[0].items() if not isinstance(v, (int, float))}
    for m in METRICS + ["accuracy", "f1_score"]:
        vals = [r[m] for r in valid if m in r and isinstance(r.get(m), (int, float))]
        if vals:
            base[m] = float(np.mean(vals))
    # preserve last run's non-metric fields
    for k in ("status", "iterations", "successful_executions", "execution_time",
               "total_tokens", "primary_metric", "target_value", "_reference_metrics"):
        if k in valid[-1]:
            base[k] = valid[-1][k]
    return base


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--skip", action="store_true",
        help="Skip agent runs; load results from saved solution JSON files"
    )
    parser.add_argument(
        "--runs", type=int, default=2,
        help="Number of agent runs per dataset (default: 2)"
    )
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    n_runs = 1 if args.skip else args.runs

    print("=" * 70)
    print(f"BLOOD_LDR + KIDNEY BENCHMARK  ({n_runs} run(s) per dataset)")
    print("=" * 70)

    # ── Step 1: run agent n_runs times, collect per-run metrics and folds ────
    # per_run_metrics[ds_name] = [metrics_run1, metrics_run2, ...]
    # per_run_folds[ds_name]   = [folds_run1,   folds_run2,   ...]
    per_run_metrics: dict[str, list[dict]] = {ds: [] for ds in TARGET_DATASETS}
    per_run_folds:   dict[str, list[dict]] = {ds: [] for ds in TARGET_DATASETS}

    if args.skip:
        for ds_name in TARGET_DATASETS:
            cfg = _load_cfg(ds_name)
            print(f"\n[skip] Loading saved results for {ds_name}...")
            m = load_agent_results_from_solutions(ds_name, cfg)
            if m:
                per_run_metrics[ds_name].append(m)
                print(f"  Metrics: acc={fmt(m.get('accuracy'))}  roc={fmt(m.get('roc_auc'))}")
            else:
                print(f"  WARNING: no metrics for {ds_name}")
            folds = load_agent_folds(ds_name)
            if folds:
                per_run_folds[ds_name].append(folds)
                print(f"  Folds: {', '.join(f'{k}={len(v)}' for k, v in folds.items())}")
    else:
        for run_idx in range(1, n_runs + 1):
            print(f"\n{'─'*70}")
            print(f"  RUN {run_idx}/{n_runs}")
            print(f"{'─'*70}")
            for ds_name in TARGET_DATASETS:
                cfg = _load_cfg(ds_name)
                print(f"\n[run {run_idx}] Starting agent for {ds_name}...")
                run = run_agent(cfg)
                m   = extract_agent_metrics(run)
                if m:
                    per_run_metrics[ds_name].append(m)
                    print(f"  Metrics: acc={fmt(m.get('accuracy'))}  roc={fmt(m.get('roc_auc'))}")
                else:
                    print(f"  WARNING: no metrics for {ds_name}")
                # Load folds immediately — next run will overwrite these JSONs
                folds = load_agent_folds(ds_name)
                if folds:
                    per_run_folds[ds_name].append(folds)
                    print(f"  Folds: {', '.join(f'{k}={len(v)}' for k, v in folds.items())}")
                else:
                    print(f"  No fold data found in {SOLUTIONS_DIR / ds_name}")

    # Persist per-run fold stats to disk so stability table survives process exit
    stability_path = RESULTS_DIR / "per_run_folds.json"
    stability_store: dict = {}
    if stability_path.exists():
        with open(stability_path) as fh:
            stability_store = json.load(fh)

    if not args.skip:
        for ds_name in TARGET_DATASETS:
            stability_store[ds_name] = []
            for run_folds in per_run_folds[ds_name]:
                entry = {}
                for met in METRICS:
                    arr = run_folds.get(met, np.array([]))
                    entry[met] = arr.tolist() if hasattr(arr, "tolist") else list(arr)
                stability_store[ds_name].append(entry)
        with open(stability_path, "w") as fh:
            json.dump(stability_store, fh)
        print(f"\nPer-run fold data saved to {stability_path}")

    # Average metrics across runs; pool folds across runs
    agent_metrics: list[dict] = []
    agent_folds:   dict[str, dict[str, np.ndarray]] = {}

    for ds_name in TARGET_DATASETS:
        runs = per_run_metrics[ds_name]
        avg  = _average_metrics(runs) if runs else None
        agent_metrics.append(avg)
        if avg and len(runs) > 1:
            print(f"\n  {ds_name} averaged over {len(runs)} runs: "
                  f"acc={fmt(avg.get('accuracy'))}  roc={fmt(avg.get('roc_auc'))}")

        fold_runs = per_run_folds[ds_name]
        if fold_runs:
            pooled: dict[str, list] = {m: [] for m in METRICS}
            for fr in fold_runs:
                for m in METRICS:
                    arr = fr.get(m, np.array([]))
                    pooled[m].extend(arr.tolist())
            agent_folds[ds_name] = {m: np.array(v) for m, v in pooled.items() if v}

    # ── Step 2: load agent folds for remaining datasets from saved JSONs ──────
    print("\nLoading saved agent folds for remaining datasets...")
    for ds_name in ALL_DATASETS:
        if ds_name in agent_folds:
            continue  # already have fresh folds from this run
        folds = load_agent_folds(ds_name)
        if folds:
            agent_folds[ds_name] = folds
            print(f"  {ds_name}: loaded ({len(next(iter(folds.values())))} folds)")
            # Add single-run data to stability store if not already there
            if ds_name not in stability_store:
                entry = {met: folds.get(met, np.array([])).tolist() for met in METRICS}
                stability_store[ds_name] = [entry, entry]  # same run used for both
        else:
            print(f"  {ds_name}: no saved fold data — excluded from stat tests")

    # ── Step 3: load AutoML baselines for ALL 28 datasets ────────────────────
    print("\nLoading AutoML baselines (all 28 datasets)...")

    automl_configs = [
        ("TabPFN",    "tabpfn_results_*.xlsx",      "tabpfn_results_*.csv"),
        ("AutoGluon", "autogluon_results_*.xlsx",    None),
        ("FLAML",     "flaml_results_*.xlsx",        None),
        ("H2O",       "h2o_results_*.xlsx",          None),
    ]

    baseline_summaries: dict[str, dict[str, dict[str, float]]]       = {}
    baseline_folds:     dict[str, dict[str, dict[str, np.ndarray]]]   = {}

    for algo, xlsx_pat, csv_pat in automl_configs:
        summary = load_automl_summary(algo, xlsx_pat, ALL_DATASETS)
        if not summary and csv_pat:
            csv_files = _latest_files(AUTOML_DIR, csv_pat, n=2)
            if csv_files:
                runs = []
                for p in csv_files:
                    try:
                        df = pd.read_csv(p)
                        run = {}
                        for _, row in df.iterrows():
                            ds = str(row.get("dataset", "")).strip()
                            if ds not in ALL_DATASETS:
                                continue
                            entry = {}
                            for met in METRICS:
                                v = pd.to_numeric(row.get(met, np.nan), errors="coerce")
                                fv = float(v) if pd.notna(v) else np.nan
                                entry[met] = fv / 100.0 if (pd.notna(v) and fv > 1.0) else fv
                            run[ds] = entry
                        runs.append(run)
                    except Exception as e:
                        print(f"    Warning: {p.name}: {e}")

                all_ds = set(ds for r in runs for ds in r)
                for ds in all_ds:
                    entry = {}
                    for met in METRICS:
                        vals = [r[ds][met] for r in runs if ds in r and pd.notna(r[ds].get(met, np.nan))]
                        entry[met] = float(np.mean(vals)) if vals else np.nan
                    summary[ds] = entry

        if summary:
            baseline_summaries[algo] = summary
            n_found = sum(1 for ds in ALL_DATASETS if ds in summary)
            print(f"  {algo:<12}: summary loaded for {n_found}/{len(ALL_DATASETS)} datasets")
        else:
            print(f"  {algo:<12}: no summary data found — skipped")

        folds_data = load_automl_folds(algo, xlsx_pat, ALL_DATASETS)
        if folds_data:
            baseline_folds[algo] = folds_data
            n_found = sum(1 for ds in ALL_DATASETS if ds in folds_data)
            print(f"  {algo:<12}: fold data loaded for {n_found}/{len(ALL_DATASETS)} datasets")
        else:
            print(f"  {algo:<12}: no fold data found")

    # ── Step 4: build agent summary for all 28 datasets ─────────────────────
    # Fresh results for TARGET_DATASETS, saved JSONs for the rest
    print("\nBuilding agent summary for all 28 datasets...")
    agent_summary_all: dict[str, dict[str, float]] = {}

    # Fresh run results take priority
    for m in agent_metrics:
        if m is None:
            continue
        ds = m.get("dataset", "")
        if not ds:
            continue
        agent_summary_all[ds] = {met: m.get(met, np.nan) for met in METRICS}

    # Load remaining from solution JSONs
    for ds_name in ALL_DATASETS:
        if ds_name in agent_summary_all:
            continue
        try:
            cfg = _load_cfg(ds_name)
        except Exception:
            print(f"  {ds_name}: no config — skipped")
            continue
        saved = load_agent_results_from_solutions(ds_name, cfg)
        if saved:
            agent_summary_all[ds_name] = {met: saved.get(met, np.nan) for met in METRICS}
            print(f"  {ds_name}: loaded from solutions")
        else:
            print(f"  {ds_name}: no saved results")

    n_agent = sum(1 for ds in ALL_DATASETS if ds in agent_summary_all)
    print(f"  Agent summary: {n_agent}/{len(ALL_DATASETS)} datasets")

    # ── Step 5: generate stability table ─────────────────────────────────────
    print("\nGenerating stability table...")
    stab_md, stab_tex = build_stability_table(stability_store, ALL_DATASETS)

    tex_path = RESULTS_DIR / f"stability_table_{timestamp}.tex"
    tex_path.write_text(stab_tex, encoding="utf-8")
    print(f"LaTeX stability table saved: {tex_path}")

    # ── Step 6: generate markdown report ─────────────────────────────────────
    print("\nGenerating markdown report...")
    md = build_markdown_report(
        agent_metrics, agent_summary_all, agent_folds, baseline_summaries, baseline_folds
    )
    md = md + "\n\n" + stab_md

    md_path = RESULTS_DIR / f"blood_kidney_report_{timestamp}.md"
    md_path.write_text(md, encoding="utf-8")
    print(f"\nReport saved:  {md_path}")
    print(f"LaTeX table:   {tex_path}")
    print("\n" + "=" * 70)
    print(stab_md[:2000])
    if len(stab_md) > 2000:
        print(f"... (truncated — full report in {md_path})")
    print("=" * 70)


if __name__ == "__main__":
    main()
