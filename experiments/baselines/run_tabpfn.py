import random
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.preprocessing import LabelEncoder
from tabpfn import TabPFNClassifier

try:
    from openpyxl import load_workbook
    from openpyxl.styles import PatternFill, Font, Alignment
    OPENPYXL_AVAILABLE = True
except ImportError:
    OPENPYXL_AVAILABLE = False

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mlagents.paths import AUTOML_TABLES_DIR, SUITE_CC18, SUITE_CTR23, SUITE_MGR26

SUITES = {"cc18": SUITE_CC18, "ctr23": SUITE_CTR23, "mgr_26": SUITE_MGR26}

# TabPFN oczekuje tokenu w TABPFN_TOKEN; w .env projektu klucz nazywa się TABPFN_3_API_KEY.
import os as _os
if not _os.environ.get("TABPFN_TOKEN") and _os.environ.get("TABPFN_3_API_KEY"):
    _os.environ["TABPFN_TOKEN"] = _os.environ["TABPFN_3_API_KEY"]
BENCHMARK_DIR = SUITE_MGR26
RESULTS_DIR = AUTOML_TABLES_DIR

load_dotenv()
def find_configs(examples_path: Path, only: list[str] = None) -> list[dict]:
    if not examples_path.exists():
        raise FileNotFoundError(f"Directory not found: {examples_path.resolve()}")

    configs = []
    for item in sorted(examples_path.iterdir()):
        if not item.is_dir():
            continue
        config_file = item / "config.yaml"
        if not config_file.exists():
            continue
        if only and item.name not in only:
            continue

        with open(config_file) as f:
            cfg = yaml.safe_load(f)

        cfg["_dir"] = item
        cfg["_name"] = item.name
        raw_path = Path(cfg["dataset_path"])
        cfg["_dataset_path"] = raw_path if raw_path.is_absolute() else item / raw_path
        configs.append(cfg)
        print(f"  Found: {item.name}")

    return configs


def run_tabpfn(cfg: dict) -> dict:
    name = cfg["_name"]
    dataset_path = cfg["_dataset_path"]

    if not dataset_path.exists():
        return {"dataset": name, "status": "error", "error": f"File not found: {dataset_path}"}

    target_col = cfg.get("target_column")
    df = pd.read_csv(dataset_path)

    if not target_col:
        target_col = df.columns[-1]
        print(f"  Warning: no target_column in config, using last column: '{target_col}'")

    if target_col not in df.columns:
        return {"dataset": name, "status": "error", "error": f"Target column '{target_col}' not found"}

    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Encode categorical features
    label_encoders = {}
    for col in X.select_dtypes(include=["object", "category"]).columns:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        label_encoders[col] = le

    # Encode target if needed
    target_le = None
    if y.dtype == object:
        target_le = LabelEncoder()
        y = pd.Series(target_le.fit_transform(y.astype(str)), name=target_col)

    n_classes = y.nunique()
    is_binary = n_classes == 2

    print(f"  {name}: {df.shape[0]} rows, {X.shape[1]} features, {n_classes} classes")

    start = time.time()

    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_SEED)

    # Collect predictions across all folds
    y_pred_all = np.zeros(len(y), dtype=int)
    y_proba_all = np.zeros((len(y), n_classes))
    fold_metrics = []

    avg = "binary" if is_binary else "weighted"

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        clf = TabPFNClassifier()
        clf.fit(X_train, y_train)
        y_pred_fold = clf.predict(X_test)
        y_proba_fold = clf.predict_proba(X_test)

        y_pred_all[test_idx] = y_pred_fold
        y_proba_all[test_idx] = y_proba_fold

        # Per-fold metrics
        fold_acc = accuracy_score(y_test, y_pred_fold)
        fold_prec = precision_score(y_test, y_pred_fold, average=avg, zero_division=0)
        fold_rec = recall_score(y_test, y_pred_fold, average=avg, zero_division=0)
        fold_f1 = f1_score(y_test, y_pred_fold, average=avg, zero_division=0)
        try:
            if is_binary:
                fold_auc = roc_auc_score(y_test, y_proba_fold[:, 1])
            else:
                fold_auc = roc_auc_score(y_test, y_proba_fold, multi_class="ovr", average="weighted")
        except ValueError:
            fold_auc = None

        fold_metrics.append({
            "accuracy": round(fold_acc, 4),
            "precision": round(fold_prec, 4),
            "recall": round(fold_rec, 4),
            "f1_score": round(fold_f1, 4),
            "roc_auc": round(fold_auc, 4) if fold_auc is not None else None,
        })

    elapsed = time.time() - start

    accuracy = accuracy_score(y, y_pred_all)
    precision_val = precision_score(y, y_pred_all, average=avg, zero_division=0)
    recall_val = recall_score(y, y_pred_all, average=avg, zero_division=0)
    f1_val = f1_score(y, y_pred_all, average=avg, zero_division=0)

    try:
        if is_binary:
            roc_auc = roc_auc_score(y, y_proba_all[:, 1])
        else:
            roc_auc = roc_auc_score(y, y_proba_all, multi_class="ovr", average="weighted")
    except ValueError:
        roc_auc = None

    return {
        "dataset": cfg["dataset_name"],
        "accuracy": round(accuracy, 4),
        "precision": round(precision_val, 4),
        "recall": round(recall_val, 4),
        "f1_score": round(f1_val, 4),
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "execution_time_s": round(elapsed, 2),
        "status": "success",
        "folds": fold_metrics,
    }


def _save_excel_with_folds(results: list[dict], summary_df: pd.DataFrame, excel_path: Path):
    metric_cols = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]

    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        summary_df.to_excel(writer, index=False, sheet_name="Summary")

        used_sheet_names = {"Summary"}
        for result in results:
            folds = result.get("folds", [])
            if not folds or result.get("status") != "success":
                continue

            dataset_name = result["dataset"]
            sheet_name = dataset_name[:31]
            # Avoid duplicate sheet names from truncation
            if sheet_name in used_sheet_names:
                sheet_name = dataset_name[:28] + f"_{len(used_sheet_names)}"
            used_sheet_names.add(sheet_name)

            rows = []
            # Mean row
            mean_row = {"fold": "mean"}
            for m in metric_cols:
                mean_row[m] = result.get(m, "N/A")
            rows.append(mean_row)

            # Per-fold rows
            for fold_idx, fold_data in enumerate(folds, start=1):
                fold_row = {"fold": f"fold_{fold_idx}"}
                for m in metric_cols:
                    fold_row[m] = fold_data.get(m, "N/A")
                rows.append(fold_row)

            fold_df = pd.DataFrame(rows, columns=["fold"] + metric_cols)
            fold_df.to_excel(writer, index=False, sheet_name=sheet_name)

    # Apply formatting
    if OPENPYXL_AVAILABLE:
        try:
            wb = load_workbook(excel_path)
            green_fill = PatternFill(start_color="C6EFCE", end_color="C6EFCE", fill_type="solid")
            header_fill = PatternFill(start_color="366092", end_color="366092", fill_type="solid")
            header_font = Font(bold=True, color="FFFFFF")
            mean_fill = PatternFill(start_color="D9E2F3", end_color="D9E2F3", fill_type="solid")

            for sheet_name in wb.sheetnames:
                ws = wb[sheet_name]
                for cell in ws[1]:
                    cell.fill = header_fill
                    cell.font = header_font

                # Highlight mean row in dataset sheets
                if sheet_name != "Summary":
                    for cell in ws[2]:
                        cell.fill = mean_fill
                        cell.font = Font(bold=True)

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

            wb.save(excel_path)
        except Exception as e:
            print(f"Warning: Could not apply Excel formatting: {e}")


def main():
    import argparse
    ap = argparse.ArgumentParser(description="TabPFN benchmark runner")
    ap.add_argument("--suite", default="mgr_26", choices=sorted(SUITES))
    ap.add_argument("--only", nargs="+", default=None, help="ogranicz do wskazanych zbiorów")
    args = ap.parse_args()
    only = args.only
    benchmark_dir = SUITES[args.suite]

    print("=" * 60)
    print("TabPFN BENCHMARK RUNNER")
    print(f"Suite: {args.suite} -> {benchmark_dir}")
    print("=" * 60)

    configs = find_configs(benchmark_dir, only=only)
    if not configs:
        print(f"\nNo configs found in {benchmark_dir}/")
        return

    print(f"\nRunning {len(configs)} dataset(s)\n")

    results = []
    for cfg in configs:
        name = cfg["_name"]
        print(f"\n--- {name} ---")
        try:
            result = run_tabpfn(cfg)
        except Exception as e:
            print(f"  ERROR: {e}")
            traceback.print_exc()
            result = {"dataset": cfg["dataset_name"], "status": "error", "error": str(e)}
        results.append(result)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Save CSV summary (without folds, for backward compatibility)
    csv_path = RESULTS_DIR / f"tabpfn_results_{timestamp}.csv"
    summary_rows = [{k: v for k, v in r.items() if k != "folds"} for r in results]
    df_results = pd.DataFrame(summary_rows)
    df_results.to_csv(csv_path, index=False)

    # Save Excel with Summary + per-dataset fold sheets
    excel_path = RESULTS_DIR / f"tabpfn_results_{timestamp}.xlsx"
    _save_excel_with_folds(results, df_results, excel_path)

    print(f"\n{'='*60}")
    print("RESULTS")
    print(f"{'='*60}")
    print(df_results.to_string(index=False))
    print(f"\nSaved CSV: {csv_path}")
    print(f"Saved Excel: {excel_path}")


if __name__ == "__main__":
    main()
