"""
Generates charts from a chosen metric for each dataset based on
benchmark result files in results/comparisons/. Produces:
  - Mean iteration charts (metric across iterations)
  - Fold charts (individual fold values per iteration)

For each of the 2 input files and their mean, outputs go to separate
subdirectories under results/charts/:
  - results/charts/run_1/   (oldest file)
  - results/charts/run_2/   (newest file)
  - results/charts/mean/    (averaged data)

Default metric: accuracy.

Usage:
    python benchmark/chart.py                  # accuracy
    python benchmark/chart.py roc_auc          # other metric
"""

import glob
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlagents.paths import CHARTS_DIR, COMPARISONS_DIR

RESULTS_COMPARE_DIR = COMPARISONS_DIR
CHART_OUTPUT_DIR = CHARTS_DIR


# ---------------------------------------------------------------------------
# File discovery
# ---------------------------------------------------------------------------

def find_agent_files() -> list[Path]:
    files = sorted(glob.glob(str(RESULTS_COMPARE_DIR / "benchmark_results_*.xlsx")))
    files = [Path(f) for f in files if not Path(f).name.startswith("~$")]
    return files[-2:] if len(files) >= 2 else files


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_dataset_sheets(path: Path, metric: str) -> dict[str, pd.DataFrame]:
    """Load per-dataset sheets from an xlsx file. Returns only mean rows
    (filters out fold rows). Adds _is_error column."""
    xls = pd.ExcelFile(path)
    dataset_data = {}

    for sheet in xls.sheet_names:
        if sheet == "Summary":
            continue
        df = pd.read_excel(xls, sheet_name=sheet)
        if metric not in df.columns or "iteration" not in df.columns:
            continue

        # Keep only mean rows (not fold rows)
        df["_iter_str"] = df["iteration"].astype(str)
        mean_mask = ~df["_iter_str"].str.contains("_fold_")
        df = df[mean_mask].copy()

        df[metric] = pd.to_numeric(df[metric], errors="coerce")

        if "status" in df.columns:
            df["_is_error"] = df["status"] != "success"
        else:
            df["_is_error"] = df[metric].isna()

        df = df.reset_index(drop=True)

        if df[metric].notna().sum() == 0 and df["_is_error"].sum() == 0:
            continue

        dataset_data[sheet] = df

    return dataset_data


def load_fold_data(path: Path, metric: str) -> dict[str, dict]:
    """Load fold-level data per dataset. Returns:
    {dataset: {"iterations": [0, 1, ...], "folds": {iter_idx: [val1, val2, ...]},
               "means": {iter_idx: mean_val}, "errors": [iter_idx, ...]}}
    """
    xls = pd.ExcelFile(path)
    result = {}

    for sheet in xls.sheet_names:
        if sheet == "Summary":
            continue
        df = pd.read_excel(xls, sheet_name=sheet)
        if metric not in df.columns or "iteration" not in df.columns:
            continue

        df[metric] = pd.to_numeric(df[metric], errors="coerce")
        df["_iter_str"] = df["iteration"].astype(str)

        # Find mean rows (iteration indices)
        mean_mask = ~df["_iter_str"].str.contains("_fold_")
        mean_df = df[mean_mask].reset_index(drop=True)

        iterations = []
        folds = {}
        means = {}
        errors = []

        for idx, row in mean_df.iterrows():
            iter_label = str(row["iteration"])
            iterations.append(idx)

            is_error = (row.get("status", "") != "success") if "status" in mean_df.columns else pd.isna(row[metric])
            if is_error:
                errors.append(idx)
                continue

            means[idx] = row[metric]

            # Collect fold rows for this iteration
            fold_mask = df["_iter_str"].str.startswith(f"{iter_label}_fold_")
            fold_rows = df[fold_mask]
            fold_vals = fold_rows[metric].dropna().tolist()
            if fold_vals:
                folds[idx] = fold_vals

        if not iterations:
            continue

        result[sheet] = {
            "iterations": iterations,
            "folds": folds,
            "means": means,
            "errors": errors,
        }

    return result


def average_dataset_sheets(data1: dict[str, pd.DataFrame],
                           data2: dict[str, pd.DataFrame],
                           metric: str) -> dict[str, pd.DataFrame]:
    """Average metric values from two runs, row-by-row (matching by index)."""
    all_sheets = sorted(set(data1) | set(data2))
    result = {}

    for sheet in all_sheets:
        df1 = data1.get(sheet)
        df2 = data2.get(sheet)

        if df1 is not None and df2 is None:
            result[sheet] = df1.copy()
            continue
        if df2 is not None and df1 is None:
            result[sheet] = df2.copy()
            continue

        # Both exist — average them row by row (min length)
        n = min(len(df1), len(df2))
        df = df1.iloc[:n].copy()

        for i in range(n):
            v1 = df1.iloc[i][metric]
            v2 = df2.iloc[i][metric]
            e1 = df1.iloc[i]["_is_error"]
            e2 = df2.iloc[i]["_is_error"]

            if e1 and e2:
                df.at[i, metric] = np.nan
                df.at[i, "_is_error"] = True
            elif e1:
                df.at[i, metric] = v2
                df.at[i, "_is_error"] = False
            elif e2:
                df.at[i, metric] = v1
                df.at[i, "_is_error"] = False
            else:
                df.at[i, metric] = (v1 + v2) / 2 if pd.notna(v1) and pd.notna(v2) else v1 if pd.notna(v1) else v2
                df.at[i, "_is_error"] = False

        result[sheet] = df.reset_index(drop=True)

    return result


def average_fold_data(fold1: dict, fold2: dict, metric: str) -> dict[str, dict]:
    """Average fold data from two runs. For each iteration, concatenate
    fold values from both runs to show combined distribution."""
    all_sheets = sorted(set(fold1) | set(fold2))
    result = {}

    for sheet in all_sheets:
        d1 = fold1.get(sheet)
        d2 = fold2.get(sheet)

        if d1 is not None and d2 is None:
            result[sheet] = d1
            continue
        if d2 is not None and d1 is None:
            result[sheet] = d2
            continue

        # Both exist — merge
        n = min(len(d1["iterations"]), len(d2["iterations"]))
        iterations = list(range(n))
        folds = {}
        means = {}
        errors = []

        for i in range(n):
            e1 = i in d1["errors"]
            e2 = i in d2["errors"]

            if e1 and e2:
                errors.append(i)
                continue

            # Combine fold values from both runs
            f1 = d1["folds"].get(i, [])
            f2 = d2["folds"].get(i, [])
            combined = f1 + f2
            if combined:
                folds[i] = combined

            # Average means
            m1 = d1["means"].get(i)
            m2 = d2["means"].get(i)
            if m1 is not None and m2 is not None:
                means[i] = (m1 + m2) / 2
            elif m1 is not None:
                means[i] = m1
            elif m2 is not None:
                means[i] = m2

        result[sheet] = {
            "iterations": iterations,
            "folds": folds,
            "means": means,
            "errors": errors,
        }

    return result


# ---------------------------------------------------------------------------
# Chart generation
# ---------------------------------------------------------------------------

def generate_mean_chart(name: str, df: pd.DataFrame, metric: str,
                        output_dir: Path):
    """Generate iteration-level mean chart (original chart.py style)."""
    fig, ax = plt.subplots(figsize=(16, 10))

    success_mask = ~df["_is_error"]
    error_mask = df["_is_error"]

    success_idx = df.index[success_mask].tolist()
    success_vals = df.loc[success_mask, metric].values

    if len(success_idx) > 0:
        ax.plot(success_idx, success_vals, marker="o", color="#4472C4",
                linewidth=3.5, markersize=12, zorder=3)
        ax.fill_between(success_idx, success_vals, alpha=0.1, color="#4472C4")

        best = max(success_vals)
        ax.axhline(y=best, color="#ED7D31", linestyle="--", linewidth=3, alpha=0.7)
        ax.text(len(df) - 1, best + 0.008, f"max: {best:.3f}", fontsize=26,
                color="#ED7D31", ha="right")

    error_idx = df.index[error_mask].tolist()

    ax.set_title(f"{name} — {metric}", fontsize=32, fontweight="bold")
    ax.set_xlabel("Iteracja", fontsize=28)
    ax.set_ylabel(metric, fontsize=28)
    ax.tick_params(axis="both", labelsize=22)

    # Scale y-axis to actual data range with padding
    if len(success_vals) > 0:
        y_min = min(success_vals)
        y_max = max(success_vals)
        y_range = y_max - y_min if y_max > y_min else 0.1
        padding = y_range * 0.15
        plot_y_min = y_min - padding
        plot_y_max = y_max + padding
    else:
        plot_y_min = -0.05
        plot_y_max = 1.05

    # Place error markers at bottom of visible range (not at y=0)
    if len(error_idx) > 0:
        error_y = plot_y_min + (plot_y_max - plot_y_min) * 0.05
        ax.scatter(error_idx, [error_y] * len(error_idx), marker="X",
                   color="#DC143C", s=200, zorder=4, label="error")
        for ei in error_idx:
            ax.annotate("error", (ei, error_y), textcoords="offset points",
                        xytext=(0, 16), ha="center", fontsize=18,
                        color="#DC143C", fontweight="bold")

    ax.set_ylim(plot_y_min, plot_y_max)
    ax.set_xlim(-0.5, len(df) - 0.5)
    ax.grid(axis="y", alpha=0.3)

    if len(error_idx) > 0:
        ax.legend(fontsize=22, loc="lower right")

    plt.tight_layout()
    out_path = output_dir / f"chart_{name}_{metric}.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()
    return out_path


def generate_fold_chart(name: str, fold_data: dict, metric: str,
                        output_dir: Path):
    """Generate fold-level chart showing individual fold values per iteration.
    Displays fold values as scattered points with a box-like spread indicator,
    and the mean as a connected line."""
    fig, ax = plt.subplots(figsize=(16, 10))

    iterations = fold_data["iterations"]
    folds = fold_data["folds"]
    means = fold_data["means"]
    errors = fold_data["errors"]

    # Plot fold scatter points per iteration
    fold_color = "#7FB3D8"
    for it_idx in iterations:
        if it_idx in folds:
            fold_vals = folds[it_idx]
            # Add jitter on x-axis for visibility
            jitter = np.random.default_rng(42).uniform(-0.15, 0.15, len(fold_vals))
            xs = [it_idx + j for j in jitter]
            ax.scatter(xs, fold_vals, color=fold_color, alpha=0.5, s=90,
                       zorder=2, edgecolors="#4472C4", linewidths=0.5)

            # Min-max range bar
            fmin, fmax = min(fold_vals), max(fold_vals)
            ax.plot([it_idx, it_idx], [fmin, fmax], color="#4472C4",
                    linewidth=2.5, alpha=0.4, zorder=1)

    # Plot mean line
    mean_iters = sorted(means.keys())
    if mean_iters:
        mean_vals = [means[i] for i in mean_iters]
        ax.plot(mean_iters, mean_vals, marker="o", color="#4472C4",
                linewidth=3.5, markersize=12, zorder=3, label="mean")

        best = max(mean_vals)
        ax.axhline(y=best, color="#ED7D31", linestyle="--", linewidth=3, alpha=0.7)
        ax.text(max(iterations), best + 0.008, f"max mean: {best:.3f}",
                fontsize=26, color="#ED7D31", ha="right")

    ax.set_title(f"{name} — {metric} (folds)", fontsize=32, fontweight="bold")
    ax.set_xlabel("Iteracja", fontsize=28)
    ax.set_ylabel(metric, fontsize=28)
    ax.tick_params(axis="both", labelsize=22)

    # Scale y-axis to actual data range with padding
    all_vals = []
    for it_idx in iterations:
        if it_idx in folds:
            all_vals.extend(folds[it_idx])
        if it_idx in means:
            all_vals.append(means[it_idx])
    if all_vals:
        y_min = min(all_vals)
        y_max = max(all_vals)
        y_range = y_max - y_min if y_max > y_min else 0.1
        padding = y_range * 0.15
        plot_y_min = y_min - padding
        plot_y_max = y_max + padding
    else:
        plot_y_min = -0.05
        plot_y_max = 1.05

    # Plot errors at bottom of visible range (not at y=0)
    if errors:
        error_y = plot_y_min + (plot_y_max - plot_y_min) * 0.05
        ax.scatter(errors, [error_y] * len(errors), marker="X", color="#DC143C",
                   s=200, zorder=4, label="error")
        for ei in errors:
            ax.annotate("error", (ei, error_y), textcoords="offset points",
                        xytext=(0, 16), ha="center", fontsize=18,
                        color="#DC143C", fontweight="bold")

    ax.set_ylim(plot_y_min, plot_y_max)

    ax.set_xlim(-0.5, max(iterations) + 0.5 if iterations else 0.5)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=22, loc="lower right")

    plt.tight_layout()
    out_path = output_dir / f"chart_{name}_{metric}_folds.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()
    return out_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    metric = sys.argv[1] if len(sys.argv) > 1 else "accuracy"

    agent_files = find_agent_files()
    if len(agent_files) < 2:
        print(f"Need 2 benchmark_results_*.xlsx in {RESULTS_COMPARE_DIR}, "
              f"found {len(agent_files)}")
        return

    file_1, file_2 = agent_files[0], agent_files[1]
    print(f"File 1 (oldest): {file_1.name}")
    print(f"File 2 (newest): {file_2.name}")
    print(f"Metric: {metric}")

    # Create output directories
    dirs = {
        "run_1": CHART_OUTPUT_DIR / "run_1",
        "run_2": CHART_OUTPUT_DIR / "run_2",
        "mean": CHART_OUTPUT_DIR / "mean",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    # Load data
    print("\nLoading mean iteration data...")
    data_1 = load_dataset_sheets(file_1, metric)
    data_2 = load_dataset_sheets(file_2, metric)
    data_mean = average_dataset_sheets(data_1, data_2, metric)

    print("Loading fold data...")
    folds_1 = load_fold_data(file_1, metric)
    folds_2 = load_fold_data(file_2, metric)
    folds_mean = average_fold_data(folds_1, folds_2, metric)

    print(f"  Run 1: {len(data_1)} datasets, {len(folds_1)} with folds")
    print(f"  Run 2: {len(data_2)} datasets, {len(folds_2)} with folds")
    print(f"  Mean:  {len(data_mean)} datasets, {len(folds_mean)} with folds")

    # Generate charts for each run
    sources = [
        ("run_1", data_1, folds_1),
        ("run_2", data_2, folds_2),
        ("mean", data_mean, folds_mean),
    ]

    for label, dataset_data, fold_data in sources:
        out_dir = dirs[label]
        print(f"\n--- {label} ---")

        count_mean = 0
        count_fold = 0

        for name in sorted(dataset_data.keys()):
            df = dataset_data[name]
            out = generate_mean_chart(name, df, metric, out_dir)
            print(f"  {out.name}")
            count_mean += 1

        for name in sorted(fold_data.keys()):
            fd = fold_data[name]
            out = generate_fold_chart(name, fd, metric, out_dir)
            print(f"  {out.name}")
            count_fold += 1

        print(f"  -> {count_mean} mean charts, {count_fold} fold charts")

    print(f"\nAll charts saved to: {CHART_OUTPUT_DIR}")


if __name__ == "__main__":
    main()
