"""
Reads 2 agent benchmark results (xlsx) and 2 TabPFN results (csv/xlsx) from
a specified directory. Generates an Excel file with sheets:
  - Mean:              average metrics of both agent files vs average of both TabPFN files
  - Latest:            newest agent vs newest TabPFN
  - Oldest:            oldest agent vs oldest TabPFN
  - Fold Stability:    std-dev across folds (agent vs TabPFN) — lower = more consistent
  - Fold-by-Fold:      per-dataset fold-1-vs-fold-1 win counts
  - Worst Fold:        minimum fold value per dataset (agent vs TabPFN)
  - Agent vs Agent:    fold-level stats comparing the two agent runs

Usage:
    python -m analysis.results_compare
"""

import glob
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import PatternFill, Font, Alignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlagents.paths import COMPARISONS_DIR

COMPARE_METRICS = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]

GREEN_FILL = PatternFill(start_color="C6EFCE", end_color="C6EFCE", fill_type="solid")
RED_FILL = PatternFill(start_color="FFC7CE", end_color="FFC7CE", fill_type="solid")
HEADER_FILL = PatternFill(start_color="366092", end_color="366092", fill_type="solid")
HEADER_FONT = Font(bold=True, color="FFFFFF")
GRAY_FILL = PatternFill(start_color="D3D3D3", end_color="D3D3D3", fill_type="solid")
SUMMARY_FILL = PatternFill(start_color="FFF2CC", end_color="FFF2CC", fill_type="solid")
SUMMARY_FONT = Font(bold=True)


# ---------------------------------------------------------------------------
# File discovery & loading
# ---------------------------------------------------------------------------

def find_files(directory: Path, pattern: str) -> list[Path]:
    files = sorted(glob.glob(str(directory / pattern)))
    files = [Path(f) for f in files if not Path(f).name.startswith("~$")]
    return files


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


def mean_of_dfs(dfs: list[pd.DataFrame]) -> pd.DataFrame:
    all_datasets = sorted(set().union(*(set(df["dataset"]) for df in dfs)))
    rows = []
    for ds in all_datasets:
        row = {"dataset": ds}
        for m in COMPARE_METRICS:
            vals = []
            for df in dfs:
                match = df[df["dataset"] == ds]
                if len(match) and pd.notna(match.iloc[0][m]):
                    vals.append(float(match.iloc[0][m]))
            row[m] = sum(vals) / len(vals) if vals else None
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Fold extraction helpers
# ---------------------------------------------------------------------------

def _load_agent_folds(path: Path) -> dict[str, np.ndarray]:
    """Return {dataset: array of shape (n_folds, n_metrics)} for the best
    iteration of each dataset in the agent xlsx.  Metric order = COMPARE_METRICS."""
    xls = pd.ExcelFile(path)
    summary = pd.read_excel(xls, sheet_name="Summary")
    datasets_in_file = set(summary["dataset"].dropna())
    result = {}

    for sheet in xls.sheet_names:
        if sheet == "Summary":
            continue
        # sheet name is dataset name (possibly truncated to 31 chars)
        ds_name = sheet
        # try matching to a known dataset name
        matched = None
        for d in datasets_in_file:
            if d[:31] == ds_name:
                matched = d
                break
        if matched is None:
            matched = ds_name

        df = pd.read_excel(xls, sheet_name=sheet)
        if "iteration" not in df.columns:
            continue

        # Find the best iteration (highest mean accuracy among successful ones)
        best_iter = None
        best_acc = -1
        for _, row in df.iterrows():
            iter_val = str(row["iteration"])
            if "_fold_" in iter_val:
                continue
            status = row.get("status", "")
            if status != "success":
                continue
            acc = pd.to_numeric(row.get("accuracy"), errors="coerce")
            if pd.notna(acc) and acc > best_acc:
                best_acc = acc
                best_iter = iter_val

        if best_iter is None:
            continue

        # Collect fold rows for that iteration
        fold_rows = df[df["iteration"].astype(str).str.startswith(f"{best_iter}_fold_")]
        if fold_rows.empty:
            continue

        folds = []
        for _, fr in fold_rows.iterrows():
            vals = [pd.to_numeric(fr.get(m), errors="coerce") for m in COMPARE_METRICS]
            folds.append(vals)

        result[matched] = np.array(folds)

    return result


def _load_tabpfn_folds(path: Path) -> dict[str, np.ndarray]:
    """Return {dataset: array of shape (n_folds, n_metrics)} for each dataset
    in the TabPFN xlsx.  Metric order = COMPARE_METRICS."""
    xls = pd.ExcelFile(path)
    summary_df = pd.read_excel(xls, sheet_name="Summary")
    datasets_in_file = set(summary_df["dataset"].dropna()) if "dataset" in summary_df.columns else set()
    result = {}

    for sheet in xls.sheet_names:
        if sheet == "Summary":
            continue
        ds_name = sheet
        matched = None
        for d in datasets_in_file:
            if d[:31] == ds_name:
                matched = d
                break
        if matched is None:
            matched = ds_name

        df = pd.read_excel(xls, sheet_name=sheet)
        fold_col = "fold" if "fold" in df.columns else ("iteration" if "iteration" in df.columns else None)
        if fold_col is None:
            continue

        fold_rows = df[df[fold_col].astype(str).str.startswith("fold_")]
        if fold_rows.empty:
            continue

        folds = []
        for _, fr in fold_rows.iterrows():
            vals = [pd.to_numeric(fr.get(m), errors="coerce") for m in COMPARE_METRICS]
            folds.append(vals)

        result[matched] = np.array(folds)

    return result


# ---------------------------------------------------------------------------
# Main comparison builder (Mean / Latest / Oldest sheets)
# ---------------------------------------------------------------------------

def build_comparison(agent_df: pd.DataFrame, tabpfn_df: pd.DataFrame):
    all_datasets = sorted(set(agent_df["dataset"]) | set(tabpfn_df["dataset"]))

    rows = []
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
                    winners.append((row_idx, f"agent_{m}"))
                    winners.append((row_idx, f"tabpfn_{m}"))
            elif a_val is not None:
                winners.append((row_idx, f"agent_{m}"))
            elif t_val is not None:
                winners.append((row_idx, f"tabpfn_{m}"))

        rows.append(row)

    columns = ["dataset"]
    for m in COMPARE_METRICS:
        columns.append(f"agent_{m}")
        columns.append(f"tabpfn_{m}")

    return pd.DataFrame(rows, columns=columns), winners, columns


def _build_summary_rows(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Build Agent Wins / TabPFN Wins / Tie count rows for a comparison sheet."""
    agent_wins = {"dataset": "Agent Wins"}
    tabpfn_wins = {"dataset": "TabPFN Wins"}
    ties = {"dataset": "Ties"}

    for m in COMPARE_METRICS:
        a_col = f"agent_{m}"
        t_col = f"tabpfn_{m}"
        if a_col not in df.columns or t_col not in df.columns:
            continue

        aw = tw = ti = 0
        for _, row in df.iterrows():
            a = row[a_col]
            t = row[t_col]
            if pd.notna(a) and pd.notna(t):
                if a > t:
                    aw += 1
                elif t > a:
                    tw += 1
                else:
                    ti += 1

        total = aw + tw + ti
        agent_wins[a_col] = f"{aw}/{total}"
        agent_wins[t_col] = ""
        tabpfn_wins[a_col] = ""
        tabpfn_wins[t_col] = f"{tw}/{total}"
        ties[a_col] = f"{ti}/{total}"
        ties[t_col] = f"{ti}/{total}"

    return pd.DataFrame([agent_wins, tabpfn_wins, ties], columns=columns)


# ---------------------------------------------------------------------------
# Fold analysis sheets
# ---------------------------------------------------------------------------

def build_fold_stability(agent_folds: dict, tabpfn_folds: dict):
    """Std-dev across folds per dataset per metric.  Lower = more stable."""
    all_datasets = sorted(set(agent_folds) | set(tabpfn_folds))

    columns = ["dataset"]
    for m in COMPARE_METRICS:
        columns.append(f"agent_{m}_std")
        columns.append(f"tabpfn_{m}_std")

    rows = []
    winners = []  # (row_idx, col_name) — winner has LOWER std

    for ds in all_datasets:
        row = {"dataset": ds}
        a = agent_folds.get(ds)
        t = tabpfn_folds.get(ds)

        for mi, m in enumerate(COMPARE_METRICS):
            a_std = float(np.nanstd(a[:, mi])) if a is not None and a.shape[0] > 1 else None
            t_std = float(np.nanstd(t[:, mi])) if t is not None and t.shape[0] > 1 else None

            row[f"agent_{m}_std"] = a_std
            row[f"tabpfn_{m}_std"] = t_std

            row_idx = len(rows)
            if a_std is not None and t_std is not None:
                if a_std < t_std:
                    winners.append((row_idx, f"agent_{m}_std"))
                elif t_std < a_std:
                    winners.append((row_idx, f"tabpfn_{m}_std"))
                else:
                    winners.append((row_idx, f"agent_{m}_std"))
                    winners.append((row_idx, f"tabpfn_{m}_std"))

        rows.append(row)

    # Summary row
    summary = {"dataset": "Agent More Stable"}
    for m in COMPARE_METRICS:
        a_col = f"agent_{m}_std"
        t_col = f"tabpfn_{m}_std"
        a_count = sum(1 for r, c in winners if c == a_col)
        total = sum(1 for r, c in winners if c in (a_col, t_col))
        summary[a_col] = f"{a_count}/{total}" if total else "N/A"
        summary[t_col] = f"{total - a_count}/{total}" if total else "N/A"
    rows.append(summary)

    return pd.DataFrame(rows, columns=columns), winners, columns


def build_fold_by_fold(agent_folds: dict, tabpfn_folds: dict):
    """Per-dataset, per-metric: how many folds agent wins vs TabPFN."""
    all_datasets = sorted(set(agent_folds) & set(tabpfn_folds))

    columns = ["dataset"]
    for m in COMPARE_METRICS:
        columns.extend([f"{m}_agent_wins", f"{m}_tabpfn_wins", f"{m}_ties"])

    rows = []
    winners = []

    for ds in all_datasets:
        a = agent_folds[ds]
        t = tabpfn_folds[ds]
        n_folds = min(a.shape[0], t.shape[0])

        row = {"dataset": ds}
        for mi, m in enumerate(COMPARE_METRICS):
            aw = tw = ti = 0
            for fi in range(n_folds):
                av = a[fi, mi]
                tv = t[fi, mi]
                if np.isnan(av) or np.isnan(tv):
                    continue
                if av > tv:
                    aw += 1
                elif tv > av:
                    tw += 1
                else:
                    ti += 1

            row[f"{m}_agent_wins"] = aw
            row[f"{m}_tabpfn_wins"] = tw
            row[f"{m}_ties"] = ti

            row_idx = len(rows)
            if aw > tw:
                winners.append((row_idx, f"{m}_agent_wins"))
            elif tw > aw:
                winners.append((row_idx, f"{m}_tabpfn_wins"))

        rows.append(row)

    # Summary row
    summary = {"dataset": "Total Datasets Won"}
    for m in COMPARE_METRICS:
        a_col = f"{m}_agent_wins"
        t_col = f"{m}_tabpfn_wins"
        a_count = sum(1 for r, c in winners if c == a_col)
        t_count = sum(1 for r, c in winners if c == t_col)
        total = a_count + t_count
        summary[a_col] = f"{a_count}/{total}" if total else "N/A"
        summary[t_col] = f"{t_count}/{total}" if total else "N/A"
        summary[f"{m}_ties"] = ""
    rows.append(summary)

    return pd.DataFrame(rows, columns=columns), winners, columns


def build_worst_fold(agent_folds: dict, tabpfn_folds: dict):
    """Minimum fold value per dataset per metric.  Higher min = better worst-case."""
    all_datasets = sorted(set(agent_folds) | set(tabpfn_folds))

    columns = ["dataset"]
    for m in COMPARE_METRICS:
        columns.append(f"agent_{m}_min")
        columns.append(f"tabpfn_{m}_min")

    rows = []
    winners = []

    for ds in all_datasets:
        row = {"dataset": ds}
        a = agent_folds.get(ds)
        t = tabpfn_folds.get(ds)

        for mi, m in enumerate(COMPARE_METRICS):
            a_min = float(np.nanmin(a[:, mi])) if a is not None and a.shape[0] > 0 else None
            t_min = float(np.nanmin(t[:, mi])) if t is not None and t.shape[0] > 0 else None

            row[f"agent_{m}_min"] = a_min
            row[f"tabpfn_{m}_min"] = t_min

            row_idx = len(rows)
            if a_min is not None and t_min is not None:
                if a_min > t_min:
                    winners.append((row_idx, f"agent_{m}_min"))
                elif t_min > a_min:
                    winners.append((row_idx, f"tabpfn_{m}_min"))
                else:
                    winners.append((row_idx, f"agent_{m}_min"))
                    winners.append((row_idx, f"tabpfn_{m}_min"))

        rows.append(row)

    # Summary row
    summary = {"dataset": "Agent Better Worst-Case"}
    for m in COMPARE_METRICS:
        a_col = f"agent_{m}_min"
        t_col = f"tabpfn_{m}_min"
        a_count = sum(1 for r, c in winners if c == a_col)
        total = sum(1 for r, c in winners if c in (a_col, t_col))
        summary[a_col] = f"{a_count}/{total}" if total else "N/A"
        summary[t_col] = f"{total - a_count}/{total}" if total else "N/A"
    rows.append(summary)

    return pd.DataFrame(rows, columns=columns), winners, columns


def build_agent_vs_agent(agent_folds_1: dict, agent_folds_2: dict,
                         label_1: str = "run1", label_2: str = "run2"):
    """Compare two agent runs at fold level: std, min, max, spread per dataset."""
    all_datasets = sorted(set(agent_folds_1) & set(agent_folds_2))

    columns = ["dataset"]
    stat_names = ["std", "min", "max", "spread"]
    for m in COMPARE_METRICS:
        for stat in stat_names:
            columns.append(f"{label_1}_{m}_{stat}")
            columns.append(f"{label_2}_{m}_{stat}")

    rows = []
    winners = []  # highlight lower std / higher min

    for ds in all_datasets:
        a1 = agent_folds_1[ds]
        a2 = agent_folds_2[ds]
        row = {"dataset": ds}

        for mi, m in enumerate(COMPARE_METRICS):
            v1 = a1[:, mi]
            v2 = a2[:, mi]

            stats_1 = {
                "std": float(np.nanstd(v1)),
                "min": float(np.nanmin(v1)),
                "max": float(np.nanmax(v1)),
                "spread": float(np.nanmax(v1) - np.nanmin(v1)),
            }
            stats_2 = {
                "std": float(np.nanstd(v2)),
                "min": float(np.nanmin(v2)),
                "max": float(np.nanmax(v2)),
                "spread": float(np.nanmax(v2) - np.nanmin(v2)),
            }

            row_idx = len(rows)
            for stat in stat_names:
                col_1 = f"{label_1}_{m}_{stat}"
                col_2 = f"{label_2}_{m}_{stat}"
                row[col_1] = stats_1[stat]
                row[col_2] = stats_2[stat]

                # For std and spread: lower is better; for min: higher is better
                if stat in ("std", "spread"):
                    if stats_1[stat] < stats_2[stat]:
                        winners.append((row_idx, col_1))
                    elif stats_2[stat] < stats_1[stat]:
                        winners.append((row_idx, col_2))
                elif stat == "min":
                    if stats_1[stat] > stats_2[stat]:
                        winners.append((row_idx, col_1))
                    elif stats_2[stat] > stats_1[stat]:
                        winners.append((row_idx, col_2))
                # max: higher is better
                elif stat == "max":
                    if stats_1[stat] > stats_2[stat]:
                        winners.append((row_idx, col_1))
                    elif stats_2[stat] > stats_1[stat]:
                        winners.append((row_idx, col_2))

        rows.append(row)

    return pd.DataFrame(rows, columns=columns), winners, columns


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------

def format_sheet(ws, winners, columns):
    for cell in ws[1]:
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center")

    col_map = {col: idx + 1 for idx, col in enumerate(columns)}

    for row_idx, col_name in winners:
        excel_row = row_idx + 2
        excel_col = col_map[col_name]
        ws.cell(row=excel_row, column=excel_col).fill = GREEN_FILL

    for row in ws.iter_rows(min_row=2, max_row=ws.max_row, min_col=2, max_col=ws.max_column):
        for cell in row:
            if cell.value is None:
                cell.fill = GRAY_FILL
                cell.value = "N/A"

    for column in ws.columns:
        max_length = 0
        col_letter = column[0].column_letter
        for cell in column:
            try:
                if len(str(cell.value)) > max_length:
                    max_length = len(str(cell.value))
            except:
                pass
        ws.column_dimensions[col_letter].width = min(max_length + 3, 30)

    ws.freeze_panes = "A2"


def format_summary_rows(ws, num_data_rows, columns):
    """Style the summary rows (Agent Wins / TabPFN Wins / Ties) at the bottom."""
    for r in range(num_data_rows + 2, ws.max_row + 1):
        for cell in ws[r]:
            cell.fill = SUMMARY_FILL
            cell.font = SUMMARY_FONT


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    input_dir = COMPARISONS_DIR
    if not input_dir.exists():
        input_dir.mkdir(parents=True, exist_ok=True)
        print(f"Created directory: {input_dir}")
        print("Place 2 agent xlsx files (benchmark_results_*.xlsx) and "
              "2 TabPFN files (tabpfn_results_*.csv or .xlsx) there.")
        return

    agent_files = find_files(input_dir, "benchmark_results_*.xlsx")
    tabpfn_xlsx = find_files(input_dir, "tabpfn_results_*.xlsx")
    tabpfn_csv = find_files(input_dir, "tabpfn_results_*.csv")
    xlsx_stems = {f.stem for f in tabpfn_xlsx}
    tabpfn_files = list(tabpfn_xlsx) + [f for f in tabpfn_csv if f.stem not in xlsx_stems]
    tabpfn_files.sort(key=lambda f: f.name)

    if len(agent_files) < 2:
        print(f"Need at least 2 agent result files (benchmark_results_*.xlsx), found {len(agent_files)}")
        return
    if len(tabpfn_files) < 2:
        print(f"Need at least 2 TabPFN result files (tabpfn_results_*.csv or .xlsx), found {len(tabpfn_files)}")
        return

    agent_files = agent_files[-2:]
    tabpfn_files = tabpfn_files[-2:]

    agent_oldest, agent_latest = agent_files[0], agent_files[1]
    tabpfn_oldest, tabpfn_latest = tabpfn_files[0], tabpfn_files[1]

    print(f"Directory: {input_dir}")
    print(f"Agent oldest:  {agent_oldest.name}")
    print(f"Agent latest:  {agent_latest.name}")
    print(f"TabPFN oldest: {tabpfn_oldest.name}")
    print(f"TabPFN latest: {tabpfn_latest.name}")

    # ---- Summary-level data ----
    agent_dfs = [load_agent_results(f) for f in agent_files]
    tabpfn_dfs = [load_tabpfn_results(f) for f in tabpfn_files]

    print("\nBuilding Mean comparison...")
    mean_agent = mean_of_dfs(agent_dfs)
    mean_tabpfn = mean_of_dfs(tabpfn_dfs)
    mean_df, mean_winners, mean_cols = build_comparison(mean_agent, mean_tabpfn)
    mean_summary = _build_summary_rows(mean_df, mean_cols)
    num_mean_data = len(mean_df)

    print("Building Latest comparison...")
    latest_agent = load_agent_results(agent_latest)
    latest_tabpfn = load_tabpfn_results(tabpfn_latest)
    latest_df, latest_winners, latest_cols = build_comparison(latest_agent, latest_tabpfn)
    latest_summary = _build_summary_rows(latest_df, latest_cols)
    num_latest_data = len(latest_df)

    print("Building Oldest comparison...")
    oldest_agent = load_agent_results(agent_oldest)
    oldest_tabpfn = load_tabpfn_results(tabpfn_oldest)
    oldest_df, oldest_winners, oldest_cols = build_comparison(oldest_agent, oldest_tabpfn)
    oldest_summary = _build_summary_rows(oldest_df, oldest_cols)
    num_oldest_data = len(oldest_df)

    # Append summary rows to data
    mean_df = pd.concat([mean_df, mean_summary], ignore_index=True)
    latest_df = pd.concat([latest_df, latest_summary], ignore_index=True)
    oldest_df = pd.concat([oldest_df, oldest_summary], ignore_index=True)

    # ---- Fold-level data ----
    print("\nLoading fold data...")
    agent_folds_1 = _load_agent_folds(agent_oldest)
    agent_folds_2 = _load_agent_folds(agent_latest)
    tabpfn_folds_1 = _load_tabpfn_folds(tabpfn_oldest)
    tabpfn_folds_2 = _load_tabpfn_folds(tabpfn_latest)

    print(f"  Agent oldest folds:  {len(agent_folds_1)} datasets")
    print(f"  Agent latest folds:  {len(agent_folds_2)} datasets")
    print(f"  TabPFN oldest folds: {len(tabpfn_folds_1)} datasets")
    print(f"  TabPFN latest folds: {len(tabpfn_folds_2)} datasets")

    # Use latest agent & latest TabPFN for fold comparisons
    print("\nBuilding Fold Stability...")
    stab_df, stab_winners, stab_cols = build_fold_stability(agent_folds_2, tabpfn_folds_2)

    print("Building Fold-by-Fold...")
    fbf_df, fbf_winners, fbf_cols = build_fold_by_fold(agent_folds_2, tabpfn_folds_2)

    print("Building Worst Fold...")
    wf_df, wf_winners, wf_cols = build_worst_fold(agent_folds_2, tabpfn_folds_2)

    print("Building Agent vs Agent Folds...")
    ava_df, ava_winners, ava_cols = build_agent_vs_agent(
        agent_folds_1, agent_folds_2,
        label_1="oldest", label_2="latest"
    )

    # ---- Write Excel ----
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = input_dir / f"results_compare_{timestamp}.xlsx"

    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        mean_df.to_excel(writer, index=False, sheet_name="Mean")
        latest_df.to_excel(writer, index=False, sheet_name="Latest")
        oldest_df.to_excel(writer, index=False, sheet_name="Oldest")
        stab_df.to_excel(writer, index=False, sheet_name="Fold Stability")
        fbf_df.to_excel(writer, index=False, sheet_name="Fold-by-Fold")
        wf_df.to_excel(writer, index=False, sheet_name="Worst Fold")
        ava_df.to_excel(writer, index=False, sheet_name="Agent vs Agent")

    wb = load_workbook(out_path)

    format_sheet(wb["Mean"], mean_winners, mean_cols)
    format_summary_rows(wb["Mean"], num_mean_data, mean_cols)

    format_sheet(wb["Latest"], latest_winners, latest_cols)
    format_summary_rows(wb["Latest"], num_latest_data, latest_cols)

    format_sheet(wb["Oldest"], oldest_winners, oldest_cols)
    format_summary_rows(wb["Oldest"], num_oldest_data, oldest_cols)

    format_sheet(wb["Fold Stability"], stab_winners, stab_cols)
    format_sheet(wb["Fold-by-Fold"], fbf_winners, fbf_cols)
    format_sheet(wb["Worst Fold"], wf_winners, wf_cols)
    format_sheet(wb["Agent vs Agent"], ava_winners, ava_cols)

    wb.save(out_path)

    print(f"\nSaved: {out_path}")

    # Console output
    print(f"\n{'='*60}")
    print("MEAN (avg of 2 agent vs avg of 2 TabPFN)")
    print(f"{'='*60}")
    print(mean_df.to_string(index=False))

    print(f"\n{'='*60}")
    print(f"LATEST ({agent_latest.name} vs {tabpfn_latest.name})")
    print(f"{'='*60}")
    print(latest_df.to_string(index=False))

    print(f"\n{'='*60}")
    print(f"OLDEST ({agent_oldest.name} vs {tabpfn_oldest.name})")
    print(f"{'='*60}")
    print(oldest_df.to_string(index=False))


if __name__ == "__main__":
    main()
