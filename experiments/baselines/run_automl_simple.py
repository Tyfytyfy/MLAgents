"""
AutoML benchmark runner — AutoGluon, FLAML, H2O AutoML, Optuna AutoML.
Same conditions as run.py: 10-fold stratified CV, identical metrics.
Each algorithm saves its own {algo}_results_{timestamp}.xlsx + .csv
to results/automl/tables/.
"""

import random
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
)
from sklearn.preprocessing import LabelEncoder

try:
    from openpyxl import load_workbook
    from openpyxl.styles import PatternFill, Font
    OPENPYXL_AVAILABLE = True
except ImportError:
    OPENPYXL_AVAILABLE = False

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mlagents.paths import AUTOML_TABLES_DIR, SUITE_MGR26

BENCHMARK_DIR = SUITE_MGR26
RESULTS_DIR = AUTOML_TABLES_DIR

METRIC_COLS = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]

TIME_PER_FOLD = 60  # seconds per fold


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------

def prepare_data(cfg: dict):
    dataset_path = cfg["_dataset_path"]
    if not dataset_path.exists():
        raise FileNotFoundError(f"File not found: {dataset_path}")

    target_col = cfg.get("target_column")
    df = pd.read_csv(dataset_path)

    if not target_col:
        target_col = df.columns[-1]
        print(f"  Warning: no target_column in config, using last column: '{target_col}'")

    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset")

    X = df.drop(columns=[target_col]).copy()
    y = df[target_col].copy()

    for col in X.select_dtypes(include=["object", "category"]).columns:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))

    if y.dtype == object or str(y.dtype) == "category":
        le = LabelEncoder()
        y = pd.Series(le.fit_transform(y.astype(str)), name=target_col)

    return X, y, target_col


def compute_fold_metrics(y_test, y_pred, y_proba, n_classes: int) -> dict:
    is_binary = n_classes == 2
    avg = "binary" if is_binary else "weighted"

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average=avg, zero_division=0)
    rec = recall_score(y_test, y_pred, average=avg, zero_division=0)
    f1 = f1_score(y_test, y_pred, average=avg, zero_division=0)

    try:
        if is_binary:
            auc = roc_auc_score(y_test, y_proba[:, 1])
        else:
            auc = roc_auc_score(y_test, y_proba, multi_class="ovr", average="weighted")
    except ValueError:
        auc = None

    return {
        "accuracy":  round(acc, 4),
        "precision": round(prec, 4),
        "recall":    round(rec, 4),
        "f1_score":  round(f1, 4),
        "roc_auc":   round(auc, 4) if auc is not None else None,
    }


# ---------------------------------------------------------------------------
# AutoGluon
# ---------------------------------------------------------------------------

def run_autogluon(cfg: dict) -> dict:
    try:
        from autogluon.tabular import TabularPredictor
    except ImportError:
        return {"dataset": cfg["dataset_name"], "status": "error",
                "error": "autogluon not installed"}

    name = cfg["_name"]
    try:
        X, y, target_col = prepare_data(cfg)
    except Exception as e:
        return {"dataset": cfg["dataset_name"], "status": "error", "error": str(e)}

    n_classes = y.nunique()
    print(f"  {name}: {len(X)} rows, {X.shape[1]} features, {n_classes} classes")

    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_SEED)
    y_pred_all = np.zeros(len(y), dtype=int)
    y_proba_all = np.zeros((len(y), n_classes))
    per_fold = []

    start_total = time.time()

    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        train_df = X_train.copy()
        train_df[target_col] = y_train.values
        test_df = X_test.copy()

        try:
            predictor = TabularPredictor(
                label=target_col,
                eval_metric="accuracy",
                verbosity=0,
                path=f"/tmp/ag_fold_{fold_idx}_{name}",
            ).fit(train_df, time_limit=TIME_PER_FOLD, presets="medium_quality")

            y_pred_fold = np.array(predictor.predict(test_df), dtype=int)
            y_proba_fold = np.array(predictor.predict_proba(test_df))
        except Exception as e:
            print(f"    Fold {fold_idx} ERROR: {e}")
            per_fold.append({m: None for m in METRIC_COLS})
            continue

        y_pred_all[test_idx] = y_pred_fold
        y_proba_all[test_idx] = y_proba_fold
        per_fold.append(compute_fold_metrics(y_test, y_pred_fold, y_proba_fold, n_classes))

    elapsed = time.time() - start_total
    overall = compute_fold_metrics(y, y_pred_all, y_proba_all, n_classes)
    return {"dataset": cfg["dataset_name"], **overall,
            "execution_time_s": round(elapsed, 2), "status": "success", "folds": per_fold}


# ---------------------------------------------------------------------------
# FLAML
# ---------------------------------------------------------------------------

def run_flaml(cfg: dict) -> dict:
    try:
        from flaml import AutoML
    except ImportError:
        return {"dataset": cfg["dataset_name"], "status": "error",
                "error": "flaml not installed"}

    name = cfg["_name"]
    try:
        X, y, _ = prepare_data(cfg)
    except Exception as e:
        return {"dataset": cfg["dataset_name"], "status": "error", "error": str(e)}

    n_classes = y.nunique()
    print(f"  {name}: {len(X)} rows, {X.shape[1]} features, {n_classes} classes")

    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_SEED)
    y_pred_all = np.zeros(len(y), dtype=int)
    y_proba_all = np.zeros((len(y), n_classes))
    per_fold = []

    start_total = time.time()

    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        try:
            model = AutoML()
            model.fit(X_train, y_train, task="classification",
                      time_budget=TIME_PER_FOLD, verbose=0)
            y_pred_fold = np.array(model.predict(X_test), dtype=int)
            y_proba_fold = np.array(model.predict_proba(X_test))
        except Exception as e:
            print(f"    Fold {fold_idx} ERROR: {e}")
            per_fold.append({m: None for m in METRIC_COLS})
            continue

        y_pred_all[test_idx] = y_pred_fold
        y_proba_all[test_idx] = y_proba_fold
        per_fold.append(compute_fold_metrics(y_test, y_pred_fold, y_proba_fold, n_classes))

    elapsed = time.time() - start_total
    overall = compute_fold_metrics(y, y_pred_all, y_proba_all, n_classes)
    return {"dataset": cfg["dataset_name"], **overall,
            "execution_time_s": round(elapsed, 2), "status": "success", "folds": per_fold}


# ---------------------------------------------------------------------------
# H2O AutoML
# ---------------------------------------------------------------------------

def run_h2o(cfg: dict) -> dict:
    try:
        import h2o
        from h2o.automl import H2OAutoML
    except ImportError:
        return {"dataset": cfg["dataset_name"], "status": "error",
                "error": "h2o not installed"}

    name = cfg["_name"]
    try:
        X, y, target_col = prepare_data(cfg)
    except Exception as e:
        return {"dataset": cfg["dataset_name"], "status": "error", "error": str(e)}

    n_classes = y.nunique()
    print(f"  {name}: {len(X)} rows, {X.shape[1]} features, {n_classes} classes")

    h2o.init(nthreads=-1, max_mem_size="4G", verbose=False)
    h2o.no_progress()

    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_SEED)
    y_pred_all = np.zeros(len(y), dtype=int)
    y_proba_all = np.zeros((len(y), n_classes))
    per_fold = []

    start_total = time.time()

    df_full = X.copy()
    df_full[target_col] = y.values
    col_names = list(X.columns)

    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
        train_df = df_full.iloc[train_idx].copy()
        test_df = df_full.iloc[test_idx].copy()
        train_df[target_col] = train_df[target_col].astype(str)
        test_df[target_col] = test_df[target_col].astype(str)

        try:
            h2o_train = h2o.H2OFrame(train_df)
            h2o_test = h2o.H2OFrame(test_df)
            h2o_train[target_col] = h2o_train[target_col].asfactor()
            h2o_test[target_col] = h2o_test[target_col].asfactor()

            aml = H2OAutoML(
                max_runtime_secs=TIME_PER_FOLD,
                seed=RANDOM_SEED,
                nfolds=0,
                verbosity=None,
            )
            aml.train(x=col_names, y=target_col, training_frame=h2o_train)

            preds = aml.leader.predict(h2o_test).as_data_frame()
            classes = sorted(df_full[target_col].unique())

            y_pred_fold = preds["predict"].astype(int).values
            proba_cols = [str(c) for c in classes if str(c) in preds.columns]
            if len(proba_cols) == n_classes:
                y_proba_fold = preds[proba_cols].values.astype(float)
            else:
                y_proba_fold = np.zeros((len(test_idx), n_classes))

        except Exception as e:
            print(f"    Fold {fold_idx} ERROR: {e}")
            per_fold.append({m: None for m in METRIC_COLS})
            continue

        y_pred_all[test_idx] = y_pred_fold
        y_proba_all[test_idx] = y_proba_fold
        y_test_fold = y.iloc[test_idx]
        per_fold.append(compute_fold_metrics(y_test_fold, y_pred_fold, y_proba_fold, n_classes))

    elapsed = time.time() - start_total
    overall = compute_fold_metrics(y, y_pred_all, y_proba_all, n_classes)
    return {"dataset": cfg["dataset_name"], **overall,
            "execution_time_s": round(elapsed, 2), "status": "success", "folds": per_fold}


# ---------------------------------------------------------------------------
# Optuna AutoML  (optuna + sklearn + LightGBM — pure Python, no native deps)
# ---------------------------------------------------------------------------

def run_optuna_automl(cfg: dict) -> dict:
    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
    except ImportError:
        return {"dataset": cfg["dataset_name"], "status": "error",
                "error": "optuna not installed"}

    name = cfg["_name"]
    try:
        X, y, _ = prepare_data(cfg)
    except Exception as e:
        return {"dataset": cfg["dataset_name"], "status": "error", "error": str(e)}

    n_classes = y.nunique()
    print(f"  {name}: {len(X)} rows, {X.shape[1]} features, {n_classes} classes")

    def _build_model(trial):
        from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier
        from sklearn.svm import SVC
        import lightgbm as lgb

        algo = trial.suggest_categorical("algo", ["rf", "et", "gbm", "lgbm", "svm"])

        if algo == "rf":
            return RandomForestClassifier(
                n_estimators=trial.suggest_int("n_est", 50, 300),
                max_depth=trial.suggest_int("max_depth", 3, 20),
                min_samples_split=trial.suggest_int("min_split", 2, 10),
                random_state=RANDOM_SEED, n_jobs=-1,
            )
        elif algo == "et":
            return ExtraTreesClassifier(
                n_estimators=trial.suggest_int("n_est", 50, 300),
                max_depth=trial.suggest_int("max_depth", 3, 20),
                random_state=RANDOM_SEED, n_jobs=-1,
            )
        elif algo == "gbm":
            return GradientBoostingClassifier(
                n_estimators=trial.suggest_int("n_est", 50, 200),
                max_depth=trial.suggest_int("max_depth", 2, 8),
                learning_rate=trial.suggest_float("lr", 0.01, 0.3, log=True),
                random_state=RANDOM_SEED,
            )
        elif algo == "lgbm":
            return lgb.LGBMClassifier(
                n_estimators=trial.suggest_int("n_est", 50, 300),
                max_depth=trial.suggest_int("max_depth", 3, 15),
                learning_rate=trial.suggest_float("lr", 0.01, 0.3, log=True),
                num_leaves=trial.suggest_int("leaves", 20, 100),
                random_state=RANDOM_SEED, n_jobs=-1, verbosity=-1,
            )
        else:  # svm
            return SVC(
                C=trial.suggest_float("C", 0.01, 100.0, log=True),
                kernel=trial.suggest_categorical("kernel", ["rbf", "poly"]),
                probability=True,
                random_state=RANDOM_SEED,
            )

    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_SEED)
    y_pred_all = np.zeros(len(y), dtype=int)
    y_proba_all = np.zeros((len(y), n_classes))
    per_fold = []

    start_total = time.time()

    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
        X_train, X_test = X.iloc[train_idx].values, X.iloc[test_idx].values
        y_train, y_test = y.iloc[train_idx].values, y.iloc[test_idx].values

        fold_start = time.time()

        try:
            def objective(trial):
                from sklearn.model_selection import cross_val_score
                m = _build_model(trial)
                scores = cross_val_score(m, X_train, y_train, cv=3,
                                         scoring="accuracy", n_jobs=-1)
                return scores.mean()

            study = optuna.create_study(direction="maximize",
                                        sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED))
            remaining = TIME_PER_FOLD - (time.time() - fold_start)
            study.optimize(objective, timeout=max(10, remaining), n_jobs=1)

            best_model = _build_model(study.best_trial)
            best_model.fit(X_train, y_train)
            y_pred_fold = np.array(best_model.predict(X_test), dtype=int)
            y_proba_fold = np.array(best_model.predict_proba(X_test))
        except Exception as e:
            print(f"    Fold {fold_idx} ERROR: {e}")
            per_fold.append({m: None for m in METRIC_COLS})
            continue

        y_pred_all[test_idx] = y_pred_fold
        y_proba_all[test_idx] = y_proba_fold
        per_fold.append(compute_fold_metrics(y_test, y_pred_fold, y_proba_fold, n_classes))

    elapsed = time.time() - start_total
    overall = compute_fold_metrics(y, y_pred_all, y_proba_all, n_classes)
    return {"dataset": cfg["dataset_name"], **overall,
            "execution_time_s": round(elapsed, 2), "status": "success", "folds": per_fold}


# ---------------------------------------------------------------------------
# Excel / CSV output
# ---------------------------------------------------------------------------

def save_results(results: list[dict], algo_name: str):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    summary_rows = [{k: v for k, v in r.items() if k != "folds"} for r in results]
    df_summary = pd.DataFrame(summary_rows)

    csv_path = RESULTS_DIR / f"{algo_name}_results_{timestamp}.csv"
    df_summary.to_csv(csv_path, index=False)

    excel_path = RESULTS_DIR / f"{algo_name}_results_{timestamp}.xlsx"
    _save_excel_with_folds(results, df_summary, excel_path)

    print(f"  Saved CSV:   {csv_path}")
    print(f"  Saved Excel: {excel_path}")
    return excel_path


def _save_excel_with_folds(results: list[dict], summary_df: pd.DataFrame, excel_path: Path):
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        summary_df.to_excel(writer, index=False, sheet_name="Summary")

        used = {"Summary"}
        for result in results:
            folds = result.get("folds", [])
            if not folds or result.get("status") != "success":
                continue

            ds = result["dataset"]
            sheet = ds[:31]
            if sheet in used:
                sheet = ds[:28] + f"_{len(used)}"
            used.add(sheet)

            rows = [{"fold": "mean", **{m: result.get(m) for m in METRIC_COLS}}]
            for i, fd in enumerate(folds, 1):
                rows.append({"fold": f"fold_{i}", **{m: fd.get(m) for m in METRIC_COLS}})

            pd.DataFrame(rows, columns=["fold"] + METRIC_COLS).to_excel(
                writer, index=False, sheet_name=sheet
            )

    if OPENPYXL_AVAILABLE:
        try:
            wb = load_workbook(excel_path)
            header_fill = PatternFill(start_color="366092", end_color="366092",
                                      fill_type="solid")
            header_font = Font(bold=True, color="FFFFFF")
            mean_fill = PatternFill(start_color="D9E2F3", end_color="D9E2F3",
                                    fill_type="solid")

            for sname in wb.sheetnames:
                ws = wb[sname]
                for cell in ws[1]:
                    cell.fill = header_fill
                    cell.font = header_font
                if sname != "Summary":
                    for cell in ws[2]:
                        cell.fill = mean_fill
                        cell.font = Font(bold=True)
                for col in ws.columns:
                    max_len = max((len(str(c.value)) for c in col if c.value), default=10)
                    ws.column_dimensions[col[0].column_letter].width = min(max_len + 3, 30)
                ws.freeze_panes = "A2"

            wb.save(excel_path)
        except Exception as e:
            print(f"  Warning: Excel formatting failed: {e}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

ALGORITHMS = [
    ("autogluon",    run_autogluon),
    ("flaml",        run_flaml),
    ("h2o",          run_h2o),
    ("optuna_automl", run_optuna_automl),
]

ONLY = None  # set to e.g. ["wine", "breast_cancer"] for testing


def main():
    print("=" * 60)
    print("AutoML BENCHMARK RUNNER")
    print(f"Algorithms : {', '.join(a for a, _ in ALGORITHMS)}")
    print(f"Time/fold  : {TIME_PER_FOLD}s")
    print("=" * 60)

    configs = find_configs(BENCHMARK_DIR, only=ONLY)
    if not configs:
        print(f"\nNo configs found in {BENCHMARK_DIR}/")
        return

    print(f"\nFound {len(configs)} dataset(s)\n")

    for algo_name, run_fn in ALGORITHMS:
        print(f"\n{'#' * 60}")
        print(f"# {algo_name.upper()}")
        print(f"{'#' * 60}\n")

        results = []
        for cfg in configs:
            name = cfg["_name"]
            print(f"\n--- {name} ---")
            try:
                result = run_fn(cfg)
            except Exception as e:
                print(f"  ERROR: {e}")
                traceback.print_exc()
                result = {"dataset": cfg["dataset_name"], "status": "error", "error": str(e)}
            results.append(result)

        summary_rows = [{k: v for k, v in r.items() if k != "folds"} for r in results]
        df = pd.DataFrame(summary_rows)
        print(f"\n{'='*60}")
        print(f"{algo_name.upper()} RESULTS")
        print(f"{'='*60}")
        print(df.to_string(index=False))

        save_results(results, algo_name)


if __name__ == "__main__":
    main()
