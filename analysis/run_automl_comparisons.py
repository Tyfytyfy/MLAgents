"""
Generates one results_compare Excel file per AutoML algorithm vs TabPFN.
Reuses all functions from results_compare.py — that file is not modified.
Output files go to results/comparisons/ as:
  results_compare_{algo}_{timestamp}.xlsx
"""

import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.results_compare import (
    find_files,
    load_agent_results,
    load_tabpfn_results,
    mean_of_dfs,
    build_comparison,
    _build_summary_rows,
    _load_agent_folds,
    _load_tabpfn_folds,
    build_fold_stability,
    build_fold_by_fold,
    build_worst_fold,
    build_agent_vs_agent,
    format_sheet,
    format_summary_rows,
)

from mlagents.paths import AUTOML_TABLES_DIR, COMPARISONS_DIR

TABPFN_RESULTS_DIR = AUTOML_TABLES_DIR
COMPARE_DIR = COMPARISONS_DIR

AUTOML_ALGOS = ["autogluon", "flaml", "h2o", "optuna_automl"]


def run_comparison_for_algo(algo_name: str, tabpfn_files: list[Path]):
    algo_files = find_files(TABPFN_RESULTS_DIR, f"{algo_name}_results_*.xlsx")
    if len(algo_files) < 2:
        print(f"  [{algo_name}] Need at least 2 result files, found {len(algo_files)} — skipping")
        return
    if len(tabpfn_files) < 2:
        print(f"  [tabpfn] Need at least 2 result files, found {len(tabpfn_files)} — skipping")
        return

    algo_files = algo_files[-2:]
    tabpfn_latest = tabpfn_files[-1]
    tabpfn_oldest = tabpfn_files[-2]
    algo_oldest, algo_latest = algo_files[0], algo_files[1]

    print(f"\n  {algo_name} oldest:  {algo_oldest.name}")
    print(f"  {algo_name} latest:  {algo_latest.name}")
    print(f"  TabPFN  oldest:  {tabpfn_oldest.name}")
    print(f"  TabPFN  latest:  {tabpfn_latest.name}")

    algo_dfs = [load_agent_results(f) for f in algo_files]
    tabpfn_dfs = [load_tabpfn_results(f) for f in [tabpfn_oldest, tabpfn_latest]]

    mean_algo = mean_of_dfs(algo_dfs)
    mean_tabpfn = mean_of_dfs(tabpfn_dfs)
    mean_df, mean_winners, mean_cols = build_comparison(mean_algo, mean_tabpfn)
    mean_summary = _build_summary_rows(mean_df, mean_cols)
    num_mean = len(mean_df)

    latest_df, latest_winners, latest_cols = build_comparison(
        load_agent_results(algo_latest), load_tabpfn_results(tabpfn_latest)
    )
    latest_summary = _build_summary_rows(latest_df, latest_cols)
    num_latest = len(latest_df)

    oldest_df, oldest_winners, oldest_cols = build_comparison(
        load_agent_results(algo_oldest), load_tabpfn_results(tabpfn_oldest)
    )
    oldest_summary = _build_summary_rows(oldest_df, oldest_cols)
    num_oldest = len(oldest_df)

    mean_df = pd.concat([mean_df, mean_summary], ignore_index=True)
    latest_df = pd.concat([latest_df, latest_summary], ignore_index=True)
    oldest_df = pd.concat([oldest_df, oldest_summary], ignore_index=True)

    algo_folds_1 = _load_agent_folds(algo_oldest)
    algo_folds_2 = _load_agent_folds(algo_latest)
    tabpfn_folds_1 = _load_tabpfn_folds(tabpfn_oldest)
    tabpfn_folds_2 = _load_tabpfn_folds(tabpfn_latest)

    stab_df, stab_winners, stab_cols = build_fold_stability(algo_folds_2, tabpfn_folds_2)
    fbf_df, fbf_winners, fbf_cols = build_fold_by_fold(algo_folds_2, tabpfn_folds_2)
    wf_df, wf_winners, wf_cols = build_worst_fold(algo_folds_2, tabpfn_folds_2)
    ava_df, ava_winners, ava_cols = build_agent_vs_agent(
        algo_folds_1, algo_folds_2, label_1="oldest", label_2="latest"
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = COMPARE_DIR / f"results_compare_{algo_name}_{timestamp}.xlsx"

    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        mean_df.to_excel(writer, index=False, sheet_name="Mean")
        latest_df.to_excel(writer, index=False, sheet_name="Latest")
        oldest_df.to_excel(writer, index=False, sheet_name="Oldest")
        stab_df.to_excel(writer, index=False, sheet_name="Fold Stability")
        fbf_df.to_excel(writer, index=False, sheet_name="Fold-by-Fold")
        wf_df.to_excel(writer, index=False, sheet_name="Worst Fold")
        ava_df.to_excel(writer, index=False, sheet_name="Algo vs Algo")

    wb = load_workbook(out_path)
    format_sheet(wb["Mean"], mean_winners, mean_cols)
    format_summary_rows(wb["Mean"], num_mean, mean_cols)
    format_sheet(wb["Latest"], latest_winners, latest_cols)
    format_summary_rows(wb["Latest"], num_latest, latest_cols)
    format_sheet(wb["Oldest"], oldest_winners, oldest_cols)
    format_summary_rows(wb["Oldest"], num_oldest, oldest_cols)
    format_sheet(wb["Fold Stability"], stab_winners, stab_cols)
    format_sheet(wb["Fold-by-Fold"], fbf_winners, fbf_cols)
    format_sheet(wb["Worst Fold"], wf_winners, wf_cols)
    format_sheet(wb["Algo vs Algo"], ava_winners, ava_cols)
    wb.save(out_path)

    print(f"  Saved: {out_path}")


def main():
    COMPARE_DIR.mkdir(parents=True, exist_ok=True)

    tabpfn_xlsx = find_files(TABPFN_RESULTS_DIR, "tabpfn_results_*.xlsx")
    tabpfn_csv = find_files(TABPFN_RESULTS_DIR, "tabpfn_results_*.csv")
    xlsx_stems = {f.stem for f in tabpfn_xlsx}
    tabpfn_files = list(tabpfn_xlsx) + [f for f in tabpfn_csv if f.stem not in xlsx_stems]
    tabpfn_files.sort(key=lambda f: f.name)

    print("=" * 60)
    print("AutoML vs TabPFN COMPARISON RUNNER")
    print("=" * 60)
    print(f"TabPFN results dir: {TABPFN_RESULTS_DIR}")
    print(f"Output dir:         {COMPARE_DIR}")
    print(f"TabPFN files found: {len(tabpfn_files)}")

    for algo in AUTOML_ALGOS:
        print(f"\n{'─'*60}")
        print(f"  {algo.upper()} vs TabPFN")
        try:
            run_comparison_for_algo(algo, tabpfn_files)
        except Exception as e:
            print(f"  ERROR for {algo}: {e}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()
