"""
Statistical comparison of all algorithms:
  Agent (2 runs), TabPFN (2 runs), AutoGluon, FLAML, H2O, Optuna AutoML.

For each metric:
  - Per-mean:  Wilcoxon pairwise + Scott-Knott ranking over all datasets
  - Per-fold:  Wilcoxon pairwise + Scott-Knott ranking over all fold values

Run this AFTER all benchmark runners have completed.
"""

import glob
from pathlib import Path

import numpy as np
import pandas as pd
import scikit_posthocs as sp
from scipy.stats import wilcoxon

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASETS = [
    'balance-scale_ldr', 'bank_ldr', 'blood_ldr', 'car_ldr',
    'circles_100', 'circles_200', 'circles_300', 'credit-g_ldr', 'diabetes_ldr',
    'kidney', 'kr-vs-kp_ldr', 'magic_ldr', 'mfeat-factors_ldr',
    'moons_100', 'moons_200', 'optdigits_ldr', 'page-blocks_ldr', 'pendigits_ldr',
    'satimage_ldr', 'segment_ldr', 'spambase_ldr', 'tic-tac-toe_ldr',
    'vehicle_ldr', 'wdbc_ldr', 'wine', 'wine-quality_ldr',
]

METRICS = ['accuracy', 'precision', 'recall', 'roc_auc']

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlagents.paths import AGENT_TABLES_DIR, AUTOML_TABLES_DIR

AGENT_RESULTS_DIR   = AGENT_TABLES_DIR
AUTOML_RESULTS_DIR  = AUTOML_TABLES_DIR


# ---------------------------------------------------------------------------
# File discovery
# ---------------------------------------------------------------------------

def _latest_files(directory: Path, pattern: str, n: int = 2) -> list[Path]:
    files = sorted(glob.glob(str(directory / pattern)))
    files = [Path(f) for f in files if not Path(f).name.startswith("~$")]
    return [Path(f) for f in files[-n:]]


def discover_files() -> dict:
    """Return {algo_label: [Path, ...]} for all algorithms found."""
    sources = {}

    agent_files = _latest_files(AGENT_RESULTS_DIR, "benchmark_results_*.xlsx", n=2)
    if agent_files:
        sources["Agent"] = agent_files
        print(f"  Agent        : {[f.name for f in agent_files]}")
    else:
        print("  Agent        : NO FILES FOUND")

    tabpfn_xlsx = _latest_files(AUTOML_RESULTS_DIR, "tabpfn_results_*.xlsx", n=2)
    tabpfn_csv  = _latest_files(AUTOML_RESULTS_DIR, "tabpfn_results_*.csv",  n=2)
    xlsx_stems  = {f.stem for f in tabpfn_xlsx}
    tabpfn_files = list(tabpfn_xlsx) + [f for f in tabpfn_csv if f.stem not in xlsx_stems]
    tabpfn_files = sorted(tabpfn_files, key=lambda f: f.name)[-2:]
    if tabpfn_files:
        sources["TabPFN"] = tabpfn_files
        print(f"  TabPFN       : {[f.name for f in tabpfn_files]}")
    else:
        print("  TabPFN       : NO FILES FOUND")

    for algo in ["autogluon", "flaml", "h2o", "optuna_automl"]:
        files = _latest_files(AUTOML_RESULTS_DIR, f"{algo}_results_*.xlsx", n=2)
        if files:
            sources[algo] = files
            print(f"  {algo:<13}: {[f.name for f in files]}")
        else:
            print(f"  {algo:<13}: NO FILES FOUND — skipped")

    return sources


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------

def _load_summary_means(path: Path) -> dict[str, dict[str, float]]:
    """Load {dataset: {metric: value}} from a Summary sheet."""
    try:
        if path.suffix == ".xlsx":
            df = pd.read_excel(path, sheet_name="Summary")
        else:
            df = pd.read_csv(path)
    except Exception as e:
        print(f"    Warning: could not load {path.name}: {e}")
        return {}

    result = {}
    for _, row in df.iterrows():
        ds = str(row.get("dataset", "")).strip()
        if not ds:
            continue
        entry = {}
        for m in METRICS:
            col = m if m in row.index else ("roc_auc" if m == "roc_auc" else None)
            if col and col in row.index:
                val = pd.to_numeric(row[col], errors="coerce")
                entry[m] = float(val) if pd.notna(val) else np.nan
            else:
                entry[m] = np.nan
        result[ds] = entry
    return result


def _load_folds_standard(path: Path) -> dict[str, dict[str, np.ndarray]]:
    """Load fold data from TabPFN / AutoML xlsx (fold column = fold_1…fold_N)."""
    try:
        xls = pd.ExcelFile(path)
    except Exception as e:
        print(f"    Warning: could not open {path.name}: {e}")
        return {}

    result = {}
    for sheet in xls.sheet_names:
        if sheet == "Summary":
            continue
        try:
            df = pd.read_excel(xls, sheet_name=sheet)
            fold_col = "fold" if "fold" in df.columns else None
            if fold_col is None:
                continue
            fold_rows = df[df[fold_col].astype(str).str.startswith("fold_")]
            if fold_rows.empty:
                continue
            entry = {}
            for m in METRICS:
                col = m
                if col not in fold_rows.columns:
                    entry[m] = np.array([])
                    continue
                entry[m] = pd.to_numeric(fold_rows[col], errors="coerce").dropna().values
            result[sheet] = entry
        except Exception:
            continue

    return result


def _load_folds_agent(path: Path) -> dict[str, dict[str, np.ndarray]]:
    """Load best-iteration fold data from Agent xlsx (iteration column)."""
    try:
        xls = pd.ExcelFile(path)
        summary = pd.read_excel(xls, sheet_name="Summary")
        known_datasets = set(summary["dataset"].dropna().astype(str))
    except Exception as e:
        print(f"    Warning: could not open {path.name}: {e}")
        return {}

    result = {}
    for sheet in xls.sheet_names:
        if sheet == "Summary":
            continue
        try:
            df = pd.read_excel(xls, sheet_name=sheet)
            if "iteration" not in df.columns:
                continue

            df["iteration"] = df["iteration"].astype(str)
            non_fold = df[~df["iteration"].str.contains("fold")].copy()
            if non_fold.empty:
                continue

            # Find dataset name match
            ds_name = sheet
            for d in known_datasets:
                if d[:31] == sheet:
                    ds_name = d
                    break

            # Find best iteration by accuracy
            best_iter = None
            best_acc = -1.0
            for _, row in non_fold.iterrows():
                if str(row.get("status", "")) != "success":
                    continue
                acc = pd.to_numeric(row.get("accuracy"), errors="coerce")
                if pd.notna(acc) and float(acc) > best_acc:
                    best_acc = float(acc)
                    best_iter = str(row["iteration"])

            if best_iter is None:
                continue

            fold_rows = df[df["iteration"].str.startswith(f"{best_iter}_fold")]
            if fold_rows.empty:
                continue

            entry = {}
            for m in METRICS:
                col = m
                if col not in fold_rows.columns:
                    entry[m] = np.array([])
                    continue
                entry[m] = pd.to_numeric(fold_rows[col], errors="coerce").dropna().values
            result[ds_name] = entry
        except Exception:
            continue

    return result


def _mean_of_summaries(summary_list: list[dict]) -> dict[str, dict[str, float]]:
    """Average multiple summary dicts (one per run) per dataset."""
    all_datasets = set()
    for s in summary_list:
        all_datasets.update(s.keys())

    result = {}
    for ds in all_datasets:
        entry = {}
        for m in METRICS:
            vals = [s[ds][m] for s in summary_list if ds in s and pd.notna(s[ds].get(m, np.nan))]
            entry[m] = float(np.mean(vals)) if vals else np.nan
        result[ds] = entry
    return result


def _merge_fold_runs(fold_runs: list[dict]) -> dict[str, dict[str, np.ndarray]]:
    """Concatenate fold arrays across multiple runs per dataset."""
    all_datasets = set()
    for r in fold_runs:
        all_datasets.update(r.keys())

    result = {}
    for ds in all_datasets:
        entry = {}
        for m in METRICS:
            arrays = [r[ds][m] for r in fold_runs if ds in r and len(r[ds].get(m, [])) > 0]
            entry[m] = np.concatenate(arrays) if arrays else np.array([])
        result[ds] = entry
    return result


# ---------------------------------------------------------------------------
# Statistical tests
# ---------------------------------------------------------------------------

def effect_size_r(stat, n):
    mean_w = n * (n + 1) / 4
    std_w  = np.sqrt(n * (n + 1) * (2 * n + 1) / 24)
    z = (stat - mean_w) / std_w
    return abs(z) / np.sqrt(n)


def interpret_r(r):
    if r < 0.1:   return "pomijalny"
    elif r < 0.3: return "mały"
    elif r < 0.5: return "średni"
    else:         return "duży"


def run_all_tests(label: str, algo_data: dict[str, dict[str, list]]):
    """
    algo_data: {algo_name: {metric: [value_per_dataset_or_fold, ...]}}
    All value lists must be aligned (same length, same order).
    """
    algo_names = list(algo_data.keys())
    print()
    print("=" * 90)
    print(f"STATISTICAL TESTS — {label}")
    print("=" * 90)

    for m in METRICS:
        arrays = {a: np.array(algo_data[a][m]) for a in algo_names}

        # Mask: keep only positions where ALL algorithms have non-NaN values
        valid = np.ones(len(next(iter(arrays.values()))), dtype=bool)
        for arr in arrays.values():
            valid &= ~np.isnan(arr)
        n = valid.sum()

        if n < 3:
            print(f"\n  {m}: not enough valid data points ({n})")
            continue

        filtered = {a: arrays[a][valid] for a in algo_names}
        means    = {a: filtered[a].mean() for a in algo_names}
        ranked   = sorted(algo_names, key=lambda a: means[a], reverse=True)

        print(f"\n  {m.upper()}")
        print(f"  {'Algorithm':<16} {'Mean':>8}   Wilcoxon vs best (p / r)")
        print(f"  {'-'*16} {'-'*8}   {'-'*35}")

        best = ranked[0]
        for a in ranked:
            mean_str = f"{means[a]:.4f}"
            if a == best:
                print(f"  {a:<16} {mean_str:>8}   — (best)")
            else:
                try:
                    stat, p = wilcoxon(filtered[best], filtered[a])
                    r = effect_size_r(stat, n)
                    sig = "✓" if p < 0.05 else "✗"
                    print(f"  {a:<16} {mean_str:>8}   W={stat:8.1f}  p={p:.4f} {sig}  r={r:.3f} ({interpret_r(r)})")
                except Exception as e:
                    print(f"  {a:<16} {mean_str:>8}   Wilcoxon error: {e}")

        # Scott-Knott via posthoc_conover across all algorithms
        try:
            rows = []
            for a in algo_names:
                for v in filtered[a]:
                    rows.append({"algorithm": a, "score": v})
            ph_df = pd.DataFrame(rows)
            ph = sp.posthoc_conover(ph_df, val_col="score", group_col="algorithm", p_adjust="holm")

            groups = [[ranked[0]]]
            for i in range(1, len(ranked)):
                prev, curr = ranked[i - 1], ranked[i]
                try:
                    p_between = ph.loc[prev, curr]
                    if p_between < 0.05:
                        groups.append([curr])
                    else:
                        groups[-1].append(curr)
                except Exception:
                    groups[-1].append(curr)

            sk_str = "  SK ranks: " + " | ".join(
                f"Rank {i+1}: {', '.join(g)}" for i, g in enumerate(groups)
            )
            print(sk_str)
        except Exception as e:
            print(f"  Scott-Knott error: {e}")

    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 90)
    print("STATISTICAL COMPARISON — ALL ALGORITHMS")
    print("=" * 90)
    print("\nDiscovering result files...")
    sources = discover_files()

    if len(sources) < 2:
        print("\nNeed at least 2 algorithms to compare. Exiting.")
        return

    # ── Load per-dataset means ───────────────────────────────────────────────
    print("\nLoading summary data...")
    algo_summaries: dict[str, dict] = {}

    for algo, files in sources.items():
        if algo == "Agent":
            runs = [_load_summary_means(f) for f in files]
            algo_summaries[algo] = _mean_of_summaries(runs)
        else:
            runs = []
            for f in files:
                if f.suffix == ".xlsx":
                    runs.append(_load_summary_means(f))
                else:
                    runs.append(_load_summary_means(f))
            algo_summaries[algo] = _mean_of_summaries(runs)

        n_loaded = sum(1 for ds in DATASETS if ds in algo_summaries[algo])
        print(f"  {algo:<16}: {n_loaded}/{len(DATASETS)} datasets loaded")

    # Build aligned per-mean arrays over shared datasets
    present_in_all = [ds for ds in DATASETS
                      if all(ds in algo_summaries[a] for a in algo_summaries)]
    print(f"\n  Datasets present in all algorithms: {len(present_in_all)}")

    mean_data: dict[str, dict[str, list]] = {a: {m: [] for m in METRICS} for a in algo_summaries}
    for ds in present_in_all:
        for a in algo_summaries:
            for m in METRICS:
                mean_data[a][m].append(algo_summaries[a].get(ds, {}).get(m, np.nan))

    run_all_tests(f"per średnia ({len(present_in_all)} zbiorów)", mean_data)

    # ── Load fold data ───────────────────────────────────────────────────────
    print("Loading fold data...")
    algo_folds: dict[str, dict] = {}

    for algo, files in sources.items():
        if algo == "Agent":
            fold_runs = [_load_folds_agent(f) for f in files]
        else:
            fold_runs = [_load_folds_standard(f) for f in files if f.suffix == ".xlsx"]

        merged = _merge_fold_runs(fold_runs)
        algo_folds[algo] = merged

        n_loaded = sum(1 for ds in DATASETS if ds in merged)
        print(f"  {algo:<16}: {n_loaded}/{len(DATASETS)} datasets with fold data")

    # Build aligned fold arrays — for each dataset, take min fold count across all algos
    fold_data: dict[str, dict[str, list]] = {a: {m: [] for m in METRICS} for a in algo_folds}

    datasets_with_folds = [
        ds for ds in DATASETS
        if all(ds in algo_folds[a] and any(len(algo_folds[a][ds].get(m, [])) > 0
                                           for m in METRICS)
               for a in algo_folds)
    ]

    for ds in datasets_with_folds:
        for m in METRICS:
            arrays = {a: algo_folds[a][ds].get(m, np.array([])) for a in algo_folds}
            min_len = min(len(arr) for arr in arrays.values())
            if min_len == 0:
                continue
            for a in algo_folds:
                fold_data[a][m].extend(arrays[a][:min_len].tolist())

    total_folds = len(fold_data[next(iter(fold_data))][METRICS[0]])
    print(f"\n  Total fold observations per algorithm: {total_folds}")

    run_all_tests("per fold", fold_data)


if __name__ == "__main__":
    main()
