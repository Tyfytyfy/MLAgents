"""
Generate agent stability table (Table: Stabilność...) from existing solution JSONs.

Run 1 = best iteration by accuracy (per dataset)
Run 2 = 2nd-best iteration by accuracy (per dataset)
Green cell = lower std/spread (more stable run).

Outputs: results/agent/tables/stability_table_<timestamp>.tex  (LaTeX)
         results/agent/tables/stability_table_<timestamp>.md   (Markdown)
"""

import json
import numpy as np
from datetime import datetime
from pathlib import Path

PROJECT_ROOT  = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlagents.paths import AGENT_SOLUTIONS_DIR, AGENT_TABLES_DIR

SOLUTIONS_DIR = AGENT_TABLES_DIR
SOL_DIR       = AGENT_SOLUTIONS_DIR
OUT_DIR       = AGENT_TABLES_DIR

ALL_DATASETS = [
    'balance-scale_ldr', 'bank_ldr', 'blood_ldr', 'breast_cancer', 'car_ldr',
    'circles_100', 'circles_200', 'circles_300', 'credit-g_ldr', 'diabetes_ldr',
    'diabetes_small', 'kidney', 'kr-vs-kp_ldr', 'magic_ldr', 'mfeat-factors_ldr',
    'moons_100', 'moons_200', 'optdigits_ldr', 'page-blocks_ldr', 'pendigits_ldr',
    'satimage_ldr', 'segment_ldr', 'spambase_ldr', 'tic-tac-toe_ldr',
    'vehicle_ldr', 'wdbc_ldr', 'wine', 'wine-quality_ldr',
]

# Some dataset names in config differ from their solutions folder names
FOLDER_MAP = {
    'wine':          'winequality-red',
    'diabetes_small': 'diabetes',
}


def load_iterations(ds_name: str) -> list[dict]:
    """Return list of (accuracy, fold_arrays) for all valid iterations."""
    folder = FOLDER_MAP.get(ds_name, ds_name)
    sol_path = SOL_DIR / folder
    if not sol_path.exists():
        return []

    results = []
    for f in sorted(sol_path.glob("metrics_iteration_*.json"),
                    key=lambda x: int(x.stem.split("_")[-1])):
        try:
            d = json.loads(f.read_text())
            if d.get("status") != "success":
                continue
            m = d.get("metrics", {})
            folds = m.get("folds", [])
            if not folds:
                continue
            acc = float(m.get("accuracy", 0))
            fold_acc = np.array([float(fd.get("accuracy", np.nan)) for fd in folds])
            fold_roc = np.array([float(fd.get("roc_auc", np.nan)) for fd in folds])
            results.append({
                "accuracy":  acc,
                "fold_acc":  fold_acc,
                "fold_roc":  fold_roc,
                "file":      f.name,
            })
        except Exception:
            continue

    return sorted(results, key=lambda x: x["accuracy"], reverse=True)


def stats(arr: np.ndarray) -> tuple[float, float]:
    """Return (std, spread=max-min) ignoring NaN."""
    v = arr[~np.isnan(arr)]
    if len(v) < 2:
        return (np.nan, np.nan)
    return (float(v.std()), float(v.max() - v.min()))


def fmt4(v: float) -> str:
    if np.isnan(v):
        return "N/A"
    return f"{v:.4f}"


def cell_tex(v: float, better: bool) -> str:
    if np.isnan(v):
        return "N/A"
    s = f"{v:.4f}".replace(".", ",")
    return (r"\cellcolor{green!25}" + s) if better else s


def cell_md(v: float, better: bool) -> str:
    if np.isnan(v):
        return "N/A"
    s = fmt4(v)
    return f"**{s}**" if better else s


def main():
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    for ds in ALL_DATASETS:
        iters = load_iterations(ds)

        if len(iters) >= 2:
            r1, r2 = iters[0], iters[1]
        elif len(iters) == 1:
            r1 = r2 = iters[0]
            print(f"  {ds}: only 1 valid iteration — Run1=Run2")
        else:
            r1 = r2 = None
            print(f"  {ds}: NO DATA")

        if r1 is None:
            rows.append((ds, None))
            continue

        acc_std1, acc_spr1 = stats(r1["fold_acc"])
        acc_std2, acc_spr2 = stats(r2["fold_acc"])
        roc_std1, roc_spr1 = stats(r1["fold_roc"])
        roc_std2, roc_spr2 = stats(r2["fold_roc"])

        rows.append((ds, {
            "acc_std":  (acc_std1, acc_std2),
            "acc_spr":  (acc_spr1, acc_spr2),
            "roc_std":  (roc_std1, roc_std2),
            "roc_spr":  (roc_spr1, roc_spr2),
            "r1_file":  r1["file"],
            "r2_file":  r2["file"],
            "r1_acc":   r1["accuracy"],
            "r2_acc":   r2["accuracy"],
        }))
        print(f"  {ds}: R1={r1['file']} (acc={r1['accuracy']:.4f}), R2={r2['file']} (acc={r2['accuracy']:.4f})")

    # ── LaTeX ───────────────────────────────────────────────────────────────
    tex = []
    tex.append(r"\begin{table}[ht]")
    tex.append(r"\caption{Stabilność wyników Systemu Agentowego między uruchomieniami, odchylenie standardowe i rozstęp foldów}")
    tex.append(r"\label{tab:agent_stability}")
    tex.append(r"\centering")
    tex.append(r"\resizebox{\textwidth}{!}{")
    tex.append(r"\begin{tabular}{|l|cc|cc|cc|cc|}")
    tex.append(r"\hline")
    tex.append(r"\textbf{Zbiór danych}")
    tex.append(r"  & \multicolumn{4}{c|}{\textbf{Accuracy}}")
    tex.append(r"  & \multicolumn{4}{c|}{\textbf{AUCROC}} \\")
    tex.append(r"\cline{2-9}")
    tex.append(r"  & \multicolumn{2}{c|}{\textbf{Std}}")
    tex.append(r"  & \multicolumn{2}{c|}{\textbf{Spread}}")
    tex.append(r"  & \multicolumn{2}{c|}{\textbf{Std}}")
    tex.append(r"  & \multicolumn{2}{c|}{\textbf{Spread}} \\")
    tex.append(r"\cline{2-9}")
    tex.append(r"  & \textbf{Run 1} & \textbf{Run 2}")
    tex.append(r"  & \textbf{Run 1} & \textbf{Run 2}")
    tex.append(r"  & \textbf{Run 1} & \textbf{Run 2}")
    tex.append(r"  & \textbf{Run 1} & \textbf{Run 2} \\")
    tex.append(r"\hline")

    # ── Markdown ────────────────────────────────────────────────────────────
    md = []
    md.append("## Stabilność wyników między uruchomieniami\n")
    md.append("Run 1 = best iteration by accuracy; Run 2 = 2nd-best iteration. **Bold** = more stable (lower value).\n")
    md.append("| Zbiór danych | Acc Std R1 | Acc Std R2 | Acc Spread R1 | Acc Spread R2 "
              "| AUCROC Std R1 | AUCROC Std R2 | AUCROC Spread R1 | AUCROC Spread R2 |")
    md.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")

    for ds, s in rows:
        ds_tex = ds.replace("_", r"\_")
        if s is None:
            tex.append(f"{ds_tex} & \\multicolumn{{8}}{{c|}}{{brak danych}} \\\\")
            md.append(f"| {ds} | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |")
            continue

        def _b(pair):
            v1, v2 = pair
            if np.isnan(v1) or np.isnan(v2): return (False, False)
            return (v1 <= v2, v2 < v1)

        b_as = _b(s["acc_std"]); b_ap = _b(s["acc_spr"])
        b_rs = _b(s["roc_std"]); b_rp = _b(s["roc_spr"])

        v = s
        tex.append(
            f"{ds_tex} & "
            f"{cell_tex(v['acc_std'][0], b_as[0])} & {cell_tex(v['acc_std'][1], b_as[1])} & "
            f"{cell_tex(v['acc_spr'][0], b_ap[0])} & {cell_tex(v['acc_spr'][1], b_ap[1])} & "
            f"{cell_tex(v['roc_std'][0], b_rs[0])} & {cell_tex(v['roc_std'][1], b_rs[1])} & "
            f"{cell_tex(v['roc_spr'][0], b_rp[0])} & {cell_tex(v['roc_spr'][1], b_rp[1])} \\\\"
        )
        md.append(
            f"| {ds} | "
            f"{cell_md(v['acc_std'][0], b_as[0])} | {cell_md(v['acc_std'][1], b_as[1])} | "
            f"{cell_md(v['acc_spr'][0], b_ap[0])} | {cell_md(v['acc_spr'][1], b_ap[1])} | "
            f"{cell_md(v['roc_std'][0], b_rs[0])} | {cell_md(v['roc_std'][1], b_rs[1])} | "
            f"{cell_md(v['roc_spr'][0], b_rp[0])} | {cell_md(v['roc_spr'][1], b_rp[1])} |"
        )

    tex.append(r"\hline")
    tex.append(r"\end{tabular}")
    tex.append(r"}")
    tex.append(r"\end{table}")

    tex_path = OUT_DIR / f"stability_table_{timestamp}.tex"
    md_path  = OUT_DIR / f"stability_table_{timestamp}.md"

    tex_path.write_text("\n".join(tex), encoding="utf-8")
    md_path.write_text("\n".join(md),  encoding="utf-8")

    print(f"\nLaTeX: {tex_path}")
    print(f"Markdown: {md_path}")


if __name__ == "__main__":
    main()
