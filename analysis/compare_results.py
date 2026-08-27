"""
Compares agent benchmark results (Excel) with TabPFN results (CSV).
Generates an Excel file with green highlighting for the winner of each metric per dataset.

Usage:
    python benchmark/compare_results.py
"""

import glob
from datetime import datetime
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import PatternFill, Font, Alignment

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlagents.paths import AGENT_TABLES_RUN2, AUTOML_TABLES_DIR

BENCHMARK_RESULTS_DIR = AGENT_TABLES_RUN2
TABPFN_RESULTS_DIR = AUTOML_TABLES_DIR

COMPARE_METRICS = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]

GREEN_FILL = PatternFill(start_color="C6EFCE", end_color="C6EFCE", fill_type="solid")
HEADER_FILL = PatternFill(start_color="366092", end_color="366092", fill_type="solid")
HEADER_FONT = Font(bold=True, color="FFFFFF")
GRAY_FILL = PatternFill(start_color="D3D3D3", end_color="D3D3D3", fill_type="solid")


def find_latest(directory: Path, pattern: str) -> Path | None:
    files = sorted(glob.glob(str(directory / pattern)))
    files = [f for f in files if not Path(f).name.startswith("~$")]
    return Path(files[-1]) if files else None


def _extract_summary(df: pd.DataFrame) -> pd.DataFrame:
    out = df[["dataset"]].copy()
    for m in COMPARE_METRICS:
        if m in df.columns:
            out[m] = pd.to_numeric(df[m], errors="coerce")
        else:
            out[m] = None
    return out


def load_agent_results(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name="Summary")
    return _extract_summary(df)


def load_tabpfn_results(path: Path) -> pd.DataFrame:
    if path.suffix == ".xlsx":
        df = pd.read_excel(path, sheet_name="Summary")
    else:
        df = pd.read_csv(path)
    df = df[df["status"] == "success"]
    return _extract_summary(df)


def load_fold_sheets(path: Path) -> dict[str, pd.DataFrame]:
    """Load per-dataset fold sheets from an Excel file. Returns {dataset_name: df}."""
    if path.suffix != ".xlsx":
        return {}
    try:
        xls = pd.ExcelFile(path)
        sheets = {}
        for name in xls.sheet_names:
            if name == "Summary":
                continue
            sheets[name] = pd.read_excel(xls, sheet_name=name)
        return sheets
    except Exception:
        return {}


def _extract_folds_from_agent_sheet(df: pd.DataFrame) -> tuple[dict, list[dict]]:
    """Extract the last iteration's mean + fold rows from an agent dataset sheet.
    Agent sheets have columns: [iteration, status, timestamp, metric1, metric2, ...]
    Rows: 0 (mean), 0_fold_1, ..., 0_fold_10, 1 (mean), 1_fold_1, ...
    Returns (mean_metrics, [fold_metrics]).
    """
    label_col = df.columns[0]  # "iteration"
    labels = df[label_col].astype(str).tolist()

    # Find the last mean row (one that doesn't contain "_fold_")
    last_mean_idx = None
    for i in range(len(labels) - 1, -1, -1):
        if "_fold_" not in labels[i]:
            last_mean_idx = i
            break

    if last_mean_idx is None:
        return {}, []

    mean_row = df.iloc[last_mean_idx]
    mean_metrics = {}
    for m in COMPARE_METRICS:
        if m in df.columns and pd.notna(mean_row[m]):
            mean_metrics[m] = float(mean_row[m])

    # Collect fold rows that follow the last mean row
    fold_rows = []
    for i in range(last_mean_idx + 1, len(labels)):
        if "_fold_" in labels[i]:
            fold_data = {}
            for m in COMPARE_METRICS:
                if m in df.columns and pd.notna(df.iloc[i][m]):
                    fold_data[m] = float(df.iloc[i][m])
            fold_rows.append(fold_data)
        else:
            break  # next iteration starts

    return mean_metrics, fold_rows


def _extract_folds_from_tabpfn_sheet(df: pd.DataFrame) -> tuple[dict, list[dict]]:
    """Extract mean + fold rows from a TabPFN dataset sheet.
    TabPFN sheets have columns: [fold, metric1, metric2, ...]
    Rows: mean, fold_1, fold_2, ...
    """
    label_col = df.columns[0]  # "fold"
    labels = df[label_col].astype(str).tolist()

    mean_metrics = {}
    fold_rows = []

    for i, label in enumerate(labels):
        row_data = {}
        for m in COMPARE_METRICS:
            if m in df.columns and pd.notna(df.iloc[i][m]):
                row_data[m] = float(df.iloc[i][m])

        if "fold" not in label.lower() or label.lower() == "mean":
            mean_metrics = row_data
        else:
            fold_rows.append(row_data)

    return mean_metrics, fold_rows


def _build_fold_comparison(dataset_name: str, agent_df: pd.DataFrame | None, tabpfn_df: pd.DataFrame | None) -> pd.DataFrame | None:
    """Build a side-by-side fold comparison for a single dataset."""
    if agent_df is None and tabpfn_df is None:
        return None

    # Extract normalized mean + folds from each source
    a_mean, a_folds = _extract_folds_from_agent_sheet(agent_df) if agent_df is not None else ({}, [])
    t_mean, t_folds = _extract_folds_from_tabpfn_sheet(tabpfn_df) if tabpfn_df is not None else ({}, [])

    metric_cols = [m for m in COMPARE_METRICS]
    columns = ["label"]
    for m in metric_cols:
        columns.append(f"agent_{m}")
        columns.append(f"tabpfn_{m}")

    rows = []

    # Mean row
    mean_row = {"label": "mean"}
    for m in metric_cols:
        mean_row[f"agent_{m}"] = a_mean.get(m)
        mean_row[f"tabpfn_{m}"] = t_mean.get(m)
    rows.append(mean_row)

    # Fold rows — align by fold number
    n_folds = max(len(a_folds), len(t_folds))
    for i in range(n_folds):
        fold_row = {"label": f"fold_{i + 1}"}
        for m in metric_cols:
            fold_row[f"agent_{m}"] = a_folds[i].get(m) if i < len(a_folds) else None
            fold_row[f"tabpfn_{m}"] = t_folds[i].get(m) if i < len(t_folds) else None
        rows.append(fold_row)

    return pd.DataFrame(rows, columns=columns)


def main():
    agent_path = find_latest(BENCHMARK_RESULTS_DIR, "benchmark_results_*.xlsx")
    # Prefer Excel (has folds), fall back to CSV
    tabpfn_path = find_latest(TABPFN_RESULTS_DIR, "tabpfn_results_*.xlsx")
    if not tabpfn_path:
        tabpfn_path = find_latest(TABPFN_RESULTS_DIR, "tabpfn_results_*.csv")

    if not agent_path:
        print("No agent results found in", BENCHMARK_RESULTS_DIR)
        return
    if not tabpfn_path:
        print("No TabPFN results found in", TABPFN_RESULTS_DIR)
        return

    print(f"Agent results: {agent_path.name}")
    print(f"TabPFN results: {tabpfn_path.name}")

    agent_df = load_agent_results(agent_path)
    tabpfn_df = load_tabpfn_results(tabpfn_path)

    # Merge on dataset
    all_datasets = sorted(set(agent_df["dataset"]) | set(tabpfn_df["dataset"]))

    rows = []
    # Track which cells are winners: list of (row_idx, col_name)
    winners = []

    for ds in all_datasets:
        row = {"dataset": ds}

        a_row = agent_df[agent_df["dataset"] == ds]
        t_row = tabpfn_df[tabpfn_df["dataset"] == ds]

        for m in COMPARE_METRICS:
            a_val = float(a_row.iloc[0][m]) if len(a_row) and pd.notna(a_row.iloc[0][m]) else None
            t_val = float(t_row.iloc[0][m]) if len(t_row) and pd.notna(t_row.iloc[0][m]) else None

            row[f"agent_{m}"] = a_val
            row[f"tabpfn_{m}"] = t_val

            row_idx = len(rows)
            if a_val is not None and t_val is not None:
                if a_val > t_val:
                    winners.append((row_idx, f"agent_{m}"))
                elif t_val > a_val:
                    winners.append((row_idx, f"tabpfn_{m}"))
                else:
                    # Tie — both green
                    winners.append((row_idx, f"agent_{m}"))
                    winners.append((row_idx, f"tabpfn_{m}"))
            elif a_val is not None:
                winners.append((row_idx, f"agent_{m}"))
            elif t_val is not None:
                winners.append((row_idx, f"tabpfn_{m}"))

        rows.append(row)

    # Build column order
    columns = ["dataset"]
    for m in COMPARE_METRICS:
        columns.append(f"agent_{m}")
        columns.append(f"tabpfn_{m}")

    result_df = pd.DataFrame(rows, columns=columns)

    # Save to Excel
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = BENCHMARK_RESULTS_DIR / f"comparison_{timestamp}.xlsx"

    # Load fold sheets from both sources
    agent_folds = load_fold_sheets(agent_path)
    tabpfn_folds = load_fold_sheets(tabpfn_path)

    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        result_df.to_excel(writer, index=False, sheet_name="Comparison")

        # Per-dataset fold comparison sheets
        all_fold_datasets = sorted(set(agent_folds.keys()) | set(tabpfn_folds.keys()))
        used_sheet_names = {"Comparison"}
        for ds_name in all_fold_datasets:
            fold_df = _build_fold_comparison(ds_name, agent_folds.get(ds_name), tabpfn_folds.get(ds_name))
            if fold_df is not None:
                sheet_name = ds_name[:31]
                if sheet_name in used_sheet_names:
                    sheet_name = ds_name[:28] + f"_{len(used_sheet_names)}"
                used_sheet_names.add(sheet_name)
                fold_df.to_excel(writer, index=False, sheet_name=sheet_name)

    # Apply formatting
    wb = load_workbook(out_path)
    ws = wb["Comparison"]

    # Header styling
    for cell in ws[1]:
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center")

    # Map column names to Excel column indices
    col_map = {col: idx + 1 for idx, col in enumerate(columns)}

    # Green fill for winners
    for row_idx, col_name in winners:
        excel_row = row_idx + 2  # +1 for header, +1 for 1-based
        excel_col = col_map[col_name]
        ws.cell(row=excel_row, column=excel_col).fill = GREEN_FILL

    # Format all sheets
    for sheet_name in wb.sheetnames:
        ws_sheet = wb[sheet_name]
        # Gray fill for N/A cells
        for row in ws_sheet.iter_rows(min_row=2, max_row=ws_sheet.max_row, min_col=2, max_col=ws_sheet.max_column):
            for cell in row:
                if cell.value is None:
                    cell.fill = GRAY_FILL
                    cell.value = "N/A"

        # Header styling for non-Comparison sheets
        if sheet_name != "Comparison":
            for cell in ws_sheet[1]:
                cell.fill = HEADER_FILL
                cell.font = HEADER_FONT
                cell.alignment = Alignment(horizontal="center")

        # Auto-width
        for column in ws_sheet.columns:
            max_length = 0
            col_letter = column[0].column_letter
            for cell in column:
                try:
                    if len(str(cell.value)) > max_length:
                        max_length = len(str(cell.value))
                except:
                    pass
            ws_sheet.column_dimensions[col_letter].width = min(max_length + 3, 30)

        ws_sheet.freeze_panes = "A2"

    wb.save(out_path)

    print(f"\nComparison saved: {out_path}")
    print(f"\n{result_df.to_string(index=False)}")


if __name__ == "__main__":
    main()
