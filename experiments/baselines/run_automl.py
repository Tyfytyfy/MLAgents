"""
AutoML benchmark pipeline — single entry point.

Steps (in order):
  1. Run AutoGluon, FLAML, H2O, Optuna AutoML across all benchmark datasets
     with 10-fold stratified CV (same conditions as TabPFN run.py).
  2. Save per-algorithm CSV + Excel results to results/automl/tables/.
  3. Run results_compare for each AutoML algo vs TabPFN.
  4. Run stat_tests across all algorithms.

SQLite checkpoint (automl_checkpoint.db) stores every completed
(algorithm, dataset) result so the script can resume after interruption
without re-running finished work.

Usage:
    python run_automl_pipeline.py
"""

import json
import random
import re
import sqlite3
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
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

PROJECT_ROOT    = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mlagents.paths import (AUTOML_CHECKPOINT, AUTOML_TABLES_DIR,
                            SUITE_CC18, SUITE_CTR23, SUITE_MGR26)

_SUITES = {"cc18": SUITE_CC18, "ctr23": SUITE_CTR23, "mgr_26": SUITE_MGR26}
# zestaw i lista zbiorów sterowalne z linii poleceń: --suite / --only
_args, _ = __import__("argparse").ArgumentParser(add_help=False).parse_known_args()
import argparse as _ap
_p = _ap.ArgumentParser(add_help=False)
_p.add_argument("--suite", default="mgr_26", choices=sorted(_SUITES))
_p.add_argument("--only", nargs="+", default=None)
_p.add_argument("--algos", nargs="+", default=None)
_cli, _ = _p.parse_known_args()
BENCHMARK_DIR   = _SUITES[_cli.suite]
RESULTS_DIR     = AUTOML_TABLES_DIR
CHECKPOINT_PATH = AUTOML_CHECKPOINT

METRIC_COLS  = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
TIME_PER_FOLD = 60   # seconds per fold per algorithm

ONLY = _cli.only     # ogranicz zbiory: --only cmc steel-plates-fault


# ═══════════════════════════════════════════════════════════════════════════════
# SQLite checkpoint
# ═══════════════════════════════════════════════════════════════════════════════

def init_db(path: Path) -> sqlite3.Connection:
    con = sqlite3.connect(str(path))
    con.execute("""
        CREATE TABLE IF NOT EXISTS results (
            algo            TEXT NOT NULL,
            dataset         TEXT NOT NULL,
            status          TEXT,
            accuracy        REAL,
            precision_val   REAL,
            recall_val      REAL,
            f1_score        REAL,
            roc_auc         REAL,
            execution_time  REAL,
            folds_json      TEXT,
            ts              TEXT,
            PRIMARY KEY (algo, dataset)
        )
    """)
    con.commit()
    return con


def is_done(con: sqlite3.Connection, algo: str, dataset: str) -> bool:
    row = con.execute(
        "SELECT status FROM results WHERE algo=? AND dataset=?", (algo, dataset)
    ).fetchone()
    return row is not None and row[0] == "success"


def save_result(con: sqlite3.Connection, algo: str, result: dict):
    folds = result.get("folds", [])
    con.execute("""
        INSERT OR REPLACE INTO results
          (algo, dataset, status, accuracy, precision_val, recall_val,
           f1_score, roc_auc, execution_time, folds_json, ts)
        VALUES (?,?,?,?,?,?,?,?,?,?,?)
    """, (
        algo,
        result.get("dataset", ""),
        result.get("status", "error"),
        result.get("accuracy"),
        result.get("precision"),
        result.get("recall"),
        result.get("f1_score"),
        result.get("roc_auc"),
        result.get("execution_time_s"),
        json.dumps(folds),
        datetime.now().isoformat(),
    ))
    con.commit()


def load_all_results(con: sqlite3.Connection, algo: str) -> list[dict]:
    rows = con.execute(
        "SELECT dataset, status, accuracy, precision_val, recall_val, "
        "f1_score, roc_auc, execution_time, folds_json "
        "FROM results WHERE algo=?", (algo,)
    ).fetchall()
    out = []
    for row in rows:
        ds, status, acc, prec, rec, f1, auc, t, folds_json = row
        result = {
            "dataset": ds,
            "status": status,
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1_score": f1,
            "roc_auc": auc,
            "execution_time_s": t,
            "folds": json.loads(folds_json) if folds_json else [],
        }
        out.append(result)
    return out


# ═══════════════════════════════════════════════════════════════════════════════
# Config loading
# ═══════════════════════════════════════════════════════════════════════════════

def find_configs(only: list[str] = None) -> list[dict]:
    configs = []
    for item in sorted(BENCHMARK_DIR.iterdir()):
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
        raw = Path(cfg["dataset_path"])
        cfg["_dataset_path"] = raw if raw.is_absolute() else item / raw
        configs.append(cfg)
    return configs


# ═══════════════════════════════════════════════════════════════════════════════
# Data helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _sanitize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Replace any character that isn't alphanumeric or underscore with '_'."""
    df = df.copy()
    df.columns = [re.sub(r"[^A-Za-z0-9_]", "_", c) for c in df.columns]
    # Deduplicate after sanitization
    seen = {}
    new_cols = []
    for c in df.columns:
        if c in seen:
            seen[c] += 1
            new_cols.append(f"{c}_{seen[c]}")
        else:
            seen[c] = 0
            new_cols.append(c)
    df.columns = new_cols
    return df


def prepare_data(cfg: dict):
    path = cfg["_dataset_path"]
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    target_col = cfg.get("target_column")
    df = pd.read_csv(path)
    df = _sanitize_columns(df)

    # target column may also have been sanitized
    sanitized_target = re.sub(r"[^A-Za-z0-9_]", "_", target_col) if target_col else None
    if sanitized_target and sanitized_target in df.columns:
        target_col = sanitized_target
    elif not target_col:
        target_col = df.columns[-1]

    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found after sanitization")

    X = df.drop(columns=[target_col]).copy()
    y = df[target_col].copy()

    for col in X.select_dtypes(include=["object", "category"]).columns:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))

    if y.dtype == object or str(y.dtype) == "category":
        le = LabelEncoder()
        y = pd.Series(le.fit_transform(y.astype(str)), name=target_col)

    return X, y, target_col


def compute_metrics(y_true, y_pred, y_proba, n_classes: int) -> dict:
    avg = "binary" if n_classes == 2 else "weighted"
    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average=avg, zero_division=0)
    rec  = recall_score(y_true, y_pred, average=avg, zero_division=0)
    f1   = f1_score(y_true, y_pred, average=avg, zero_division=0)
    try:
        auc = (roc_auc_score(y_true, y_proba[:, 1])
               if n_classes == 2
               else roc_auc_score(y_true, y_proba, multi_class="ovr", average="weighted"))
    except ValueError:
        auc = None
    return {
        "accuracy":  round(acc,  4),
        "precision": round(prec, 4),
        "recall":    round(rec,  4),
        "f1_score":  round(f1,   4),
        "roc_auc":   round(auc,  4) if auc is not None else None,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Generic 10-fold CV runner
# ═══════════════════════════════════════════════════════════════════════════════

def _run_cv(cfg: dict, build_fn) -> dict:
    try:
        X, y, _ = prepare_data(cfg)
    except Exception as e:
        return {"dataset": cfg["dataset_name"], "status": "error", "error": str(e)}

    n_classes = y.nunique()
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_SEED)

    y_pred_all  = np.zeros(len(y), dtype=int)
    y_proba_all = np.zeros((len(y), n_classes))
    per_fold    = []
    start       = time.time()

    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
        X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
        y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]
        try:
            model = build_fn(TIME_PER_FOLD)
            model.fit(X_tr, y_tr)
            y_pred  = np.array(model.predict(X_te), dtype=int)
            y_proba = np.array(model.predict_proba(X_te))
        except Exception as e:
            print(f"    Fold {fold_idx} ERROR: {e}")
            per_fold.append({m: None for m in METRIC_COLS})
            continue

        y_pred_all[test_idx]  = y_pred
        y_proba_all[test_idx] = y_proba
        per_fold.append(compute_metrics(y_te, y_pred, y_proba, n_classes))

    overall = compute_metrics(y, y_pred_all, y_proba_all, n_classes)
    return {
        "dataset": cfg["dataset_name"],
        **overall,
        "execution_time_s": round(time.time() - start, 2),
        "status": "success",
        "folds": per_fold,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Algorithm runners
# ═══════════════════════════════════════════════════════════════════════════════

# ── AutoGluon ─────────────────────────────────────────────────────────────────

def run_autogluon(cfg: dict) -> dict:
    try:
        from autogluon.tabular import TabularPredictor
    except ImportError:
        return {"dataset": cfg["dataset_name"], "status": "error", "error": "autogluon not installed"}

    try:
        X, y, target_col = prepare_data(cfg)
    except Exception as e:
        return {"dataset": cfg["dataset_name"], "status": "error", "error": str(e)}

    n_classes = y.nunique()
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_SEED)

    y_pred_all  = np.zeros(len(y), dtype=int)
    y_proba_all = np.zeros((len(y), n_classes))
    per_fold    = []
    start       = time.time()

    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
        X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
        y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]

        train_df = X_tr.copy(); train_df[target_col] = y_tr.values

        try:
            pred = TabularPredictor(
                label=target_col, eval_metric="accuracy", verbosity=0,
                path=f"/tmp/ag_{cfg['_name']}_fold{fold_idx}",
            ).fit(train_df, time_limit=TIME_PER_FOLD, presets="medium_quality")
            y_pred  = np.array(pred.predict(X_te), dtype=int)
            y_proba = np.array(pred.predict_proba(X_te))
        except Exception as e:
            print(f"    Fold {fold_idx} ERROR: {e}")
            per_fold.append({m: None for m in METRIC_COLS})
            continue

        y_pred_all[test_idx]  = y_pred
        y_proba_all[test_idx] = y_proba
        per_fold.append(compute_metrics(y_te, y_pred, y_proba, n_classes))

    overall = compute_metrics(y, y_pred_all, y_proba_all, n_classes)
    return {"dataset": cfg["dataset_name"], **overall,
            "execution_time_s": round(time.time() - start, 2),
            "status": "success", "folds": per_fold}


# ── FLAML ─────────────────────────────────────────────────────────────────────

class _FlamlWrapper:
    def __init__(self, budget):
        from flaml import AutoML
        self._m = AutoML()
        self._b = budget
    def fit(self, X, y):
        self._m.fit(X, y, task="classification", time_budget=self._b, verbose=0)
    def predict(self, X):
        return self._m.predict(X)
    def predict_proba(self, X):
        return self._m.predict_proba(X)


def run_flaml(cfg: dict) -> dict:
    try:
        from flaml import AutoML  # noqa
    except ImportError:
        return {"dataset": cfg["dataset_name"], "status": "error", "error": "flaml not installed"}
    return _run_cv(cfg, lambda t: _FlamlWrapper(t))


# ── H2O AutoML ────────────────────────────────────────────────────────────────

def run_h2o(cfg: dict) -> dict:
    try:
        import h2o
        from h2o.automl import H2OAutoML
    except ImportError:
        return {"dataset": cfg["dataset_name"], "status": "error", "error": "h2o not installed"}

    try:
        X, y, target_col = prepare_data(cfg)
    except Exception as e:
        return {"dataset": cfg["dataset_name"], "status": "error", "error": str(e)}

    n_classes = y.nunique()
    h2o.init(nthreads=-1, max_mem_size="4G", verbose=False)
    h2o.no_progress()

    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_SEED)
    y_pred_all  = np.zeros(len(y), dtype=int)
    y_proba_all = np.zeros((len(y), n_classes))
    per_fold    = []
    start       = time.time()

    df_full = X.copy(); df_full[target_col] = y.values
    feat_cols = list(X.columns)
    classes   = sorted(y.unique())

    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
        tr = df_full.iloc[train_idx].copy()
        te = df_full.iloc[test_idx].copy()
        tr[target_col] = tr[target_col].astype(str)
        te[target_col] = te[target_col].astype(str)

        try:
            h_tr = h2o.H2OFrame(tr); h_tr[target_col] = h_tr[target_col].asfactor()
            h_te = h2o.H2OFrame(te); h_te[target_col] = h_te[target_col].asfactor()

            aml = H2OAutoML(max_runtime_secs=TIME_PER_FOLD, seed=RANDOM_SEED,
                            nfolds=0, verbosity=None)
            aml.train(x=feat_cols, y=target_col, training_frame=h_tr)

            preds = aml.leader.predict(h_te).as_data_frame()
            y_pred  = preds["predict"].astype(int).values
            pcols   = [str(c) for c in classes if str(c) in preds.columns]
            y_proba = preds[pcols].values.astype(float) if len(pcols) == n_classes \
                      else np.zeros((len(test_idx), n_classes))
        except Exception as e:
            print(f"    Fold {fold_idx} ERROR: {e}")
            per_fold.append({m: None for m in METRIC_COLS})
            continue

        y_pred_all[test_idx]  = y_pred
        y_proba_all[test_idx] = y_proba
        per_fold.append(compute_metrics(y.iloc[test_idx], y_pred, y_proba, n_classes))

    overall = compute_metrics(y, y_pred_all, y_proba_all, n_classes)
    return {"dataset": cfg["dataset_name"], **overall,
            "execution_time_s": round(time.time() - start, 2),
            "status": "success", "folds": per_fold}


# ── Optuna AutoML ─────────────────────────────────────────────────────────────

class _OptunaWrapper:
    def __init__(self, budget):
        self._budget = budget
        self._model  = None

    def fit(self, X, y):
        import optuna
        from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier
        from sklearn.svm import SVC
        import lightgbm as lgb

        optuna.logging.set_verbosity(optuna.logging.WARNING)

        X_vals = X.values if hasattr(X, "values") else X
        y_vals = y.values if hasattr(y, "values") else y

        def objective(trial):
            from sklearn.model_selection import cross_val_score
            algo = trial.suggest_categorical("algo", ["rf", "et", "gbm", "lgbm", "svm"])
            if algo == "rf":
                m = RandomForestClassifier(
                    n_estimators=trial.suggest_int("n_est", 50, 300),
                    max_depth=trial.suggest_int("depth", 3, 20),
                    random_state=RANDOM_SEED, n_jobs=-1)
            elif algo == "et":
                m = ExtraTreesClassifier(
                    n_estimators=trial.suggest_int("n_est", 50, 300),
                    max_depth=trial.suggest_int("depth", 3, 20),
                    random_state=RANDOM_SEED, n_jobs=-1)
            elif algo == "gbm":
                m = GradientBoostingClassifier(
                    n_estimators=trial.suggest_int("n_est", 50, 200),
                    max_depth=trial.suggest_int("depth", 2, 8),
                    learning_rate=trial.suggest_float("lr", 0.01, 0.3, log=True),
                    random_state=RANDOM_SEED)
            elif algo == "lgbm":
                m = lgb.LGBMClassifier(
                    n_estimators=trial.suggest_int("n_est", 50, 300),
                    max_depth=trial.suggest_int("depth", 3, 15),
                    learning_rate=trial.suggest_float("lr", 0.01, 0.3, log=True),
                    num_leaves=trial.suggest_int("leaves", 20, 100),
                    random_state=RANDOM_SEED, n_jobs=-1, verbosity=-1)
            else:
                m = SVC(C=trial.suggest_float("C", 0.01, 100.0, log=True),
                        kernel=trial.suggest_categorical("kernel", ["rbf", "poly"]),
                        probability=True, random_state=RANDOM_SEED)
            return cross_val_score(m, X_vals, y_vals, cv=3,
                                   scoring="accuracy", n_jobs=-1).mean()

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED))
        study.optimize(objective, timeout=self._budget, n_jobs=1)

        # Rebuild best model and fit on full fold training data
        self._model = self._build_best(study.best_trial)
        self._model.fit(X_vals, y_vals)

    def _build_best(self, trial):
        from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier
        from sklearn.svm import SVC
        import lightgbm as lgb
        p = trial.params
        algo = p["algo"]
        if algo == "rf":
            return RandomForestClassifier(n_estimators=p["n_est"], max_depth=p["depth"],
                                          random_state=RANDOM_SEED, n_jobs=-1)
        elif algo == "et":
            return ExtraTreesClassifier(n_estimators=p["n_est"], max_depth=p["depth"],
                                        random_state=RANDOM_SEED, n_jobs=-1)
        elif algo == "gbm":
            return GradientBoostingClassifier(n_estimators=p["n_est"], max_depth=p["depth"],
                                              learning_rate=p["lr"], random_state=RANDOM_SEED)
        elif algo == "lgbm":
            return lgb.LGBMClassifier(n_estimators=p["n_est"], max_depth=p["depth"],
                                      learning_rate=p["lr"], num_leaves=p["leaves"],
                                      random_state=RANDOM_SEED, n_jobs=-1, verbosity=-1)
        else:
            return SVC(C=p["C"], kernel=p["kernel"], probability=True,
                       random_state=RANDOM_SEED)

    def predict(self, X):
        X_vals = X.values if hasattr(X, "values") else X
        return self._model.predict(X_vals)

    def predict_proba(self, X):
        X_vals = X.values if hasattr(X, "values") else X
        return self._model.predict_proba(X_vals)


def run_optuna_automl(cfg: dict) -> dict:
    try:
        import optuna  # noqa
    except ImportError:
        return {"dataset": cfg["dataset_name"], "status": "error", "error": "optuna not installed"}
    return _run_cv(cfg, lambda t: _OptunaWrapper(t))


# ═══════════════════════════════════════════════════════════════════════════════
# Excel / CSV output
# ═══════════════════════════════════════════════════════════════════════════════

def _save_excel(results: list[dict], algo: str) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    summary_rows = [{k: v for k, v in r.items() if k != "folds"} for r in results]
    df = pd.DataFrame(summary_rows)

    csv_path   = RESULTS_DIR / f"{algo}_results_{ts}.csv"
    excel_path = RESULTS_DIR / f"{algo}_results_{ts}.xlsx"
    df.to_csv(csv_path, index=False)

    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Summary")
        used = {"Summary"}
        for r in results:
            folds = r.get("folds", [])
            if not folds or r.get("status") != "success":
                continue
            ds    = r["dataset"]
            sheet = ds[:31]
            if sheet in used:
                sheet = ds[:28] + f"_{len(used)}"
            used.add(sheet)
            rows = [{"fold": "mean", **{m: r.get(m) for m in METRIC_COLS}}]
            for i, fd in enumerate(folds, 1):
                rows.append({"fold": f"fold_{i}", **{m: fd.get(m) for m in METRIC_COLS}})
            pd.DataFrame(rows, columns=["fold"] + METRIC_COLS).to_excel(
                writer, index=False, sheet_name=sheet)

    if OPENPYXL_AVAILABLE:
        try:
            wb = load_workbook(excel_path)
            hf = PatternFill(start_color="366092", end_color="366092", fill_type="solid")
            mf = PatternFill(start_color="D9E2F3", end_color="D9E2F3", fill_type="solid")
            hfont = Font(bold=True, color="FFFFFF")
            for sname in wb.sheetnames:
                ws = wb[sname]
                for cell in ws[1]:
                    cell.fill = hf; cell.font = hfont
                if sname != "Summary":
                    for cell in ws[2]:
                        cell.fill = mf; cell.font = Font(bold=True)
                for col in ws.columns:
                    mx = max((len(str(c.value)) for c in col if c.value), default=10)
                    ws.column_dimensions[col[0].column_letter].width = min(mx + 3, 30)
                ws.freeze_panes = "A2"
            wb.save(excel_path)
        except Exception as e:
            print(f"  Warning: Excel formatting failed: {e}")

    print(f"  Saved: {excel_path.name}")
    return excel_path


# ═══════════════════════════════════════════════════════════════════════════════
# Step 2 — run results_compare for each algo vs TabPFN
# ═══════════════════════════════════════════════════════════════════════════════

def run_comparisons():
    import glob as _glob
    from benchmark.run_automl_comparisons import run_comparison_for_algo, TABPFN_RESULTS_DIR, COMPARE_DIR
    from benchmark.results_compare import find_files

    COMPARE_DIR.mkdir(parents=True, exist_ok=True)

    tabpfn_xlsx = find_files(TABPFN_RESULTS_DIR, "tabpfn_results_*.xlsx")
    tabpfn_csv  = find_files(TABPFN_RESULTS_DIR, "tabpfn_results_*.csv")
    xlsx_stems  = {f.stem for f in tabpfn_xlsx}
    tabpfn_files = sorted(
        list(tabpfn_xlsx) + [f for f in tabpfn_csv if f.stem not in xlsx_stems],
        key=lambda f: f.name)

    for algo in ["autogluon", "flaml"]:
        print(f"\n  Comparing {algo} vs TabPFN...")
        try:
            run_comparison_for_algo(algo, tabpfn_files)
        except Exception as e:
            print(f"  ERROR for {algo}: {e}")
            traceback.print_exc()


# ═══════════════════════════════════════════════════════════════════════════════
# Step 3 — statistical tests
# ═══════════════════════════════════════════════════════════════════════════════

def run_stat_tests():
    import importlib, sys
    # Re-import fresh so it runs as a function call rather than top-level script
    spec = importlib.util.spec_from_file_location(
        "stat_tests", str(PROJECT_ROOT / "analysis" / "stat_tests.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main()


# ═══════════════════════════════════════════════════════════════════════════════
# Main pipeline
# ═══════════════════════════════════════════════════════════════════════════════

ALGORITHMS = [
    ("autogluon",    run_autogluon),
    ("flaml",        run_flaml),
]


def main():
    global ALGORITHMS
    if _cli.algos:
        ALGORITHMS = [(a, f) for a, f in ALGORITHMS if a in _cli.algos]
    print("=" * 70)
    print("AutoML BENCHMARK PIPELINE")
    print(f"Suite      : {_cli.suite} -> {BENCHMARK_DIR}")
    print(f"Algorithms : {', '.join(a for a, _ in ALGORITHMS)}")
    print(f"Time/fold  : {TIME_PER_FOLD}s")
    print(f"Checkpoint : {CHECKPOINT_PATH}")
    print("=" * 70)

    configs = find_configs(ONLY)
    if not configs:
        print(f"No configs found in {BENCHMARK_DIR}")
        return
    print(f"\nFound {len(configs)} dataset(s)\n")

    con = init_db(CHECKPOINT_PATH)

    # ── Step 1: run all algorithms ──────────────────────────────────────────
    for algo_name, run_fn in ALGORITHMS:
        print(f"\n{'#' * 70}")
        print(f"# {algo_name.upper()}")
        print(f"{'#' * 70}\n")

        for cfg in configs:
            ds_name = cfg["dataset_name"]
            name    = cfg["_name"]

            if is_done(con, algo_name, ds_name):
                print(f"  [skip] {name} — already in checkpoint")
                continue

            print(f"\n--- {name} ---")
            print(f"  {cfg['_dataset_path'].stem}: ", end="", flush=True)

            try:
                result = run_fn(cfg)
            except Exception as e:
                print(f"\n  ERROR: {e}")
                traceback.print_exc()
                result = {"dataset": ds_name, "status": "error", "error": str(e)}

            if result.get("status") == "success":
                m = result
                print(f"acc={m.get('accuracy','?')}  "
                      f"f1={m.get('f1_score','?')}  "
                      f"auc={m.get('roc_auc','?')}  "
                      f"t={m.get('execution_time_s','?')}s")
            else:
                print(f"\n  FAILED: {result.get('error', 'unknown')}")

            save_result(con, algo_name, result)

        # Save Excel/CSV for this algorithm from checkpoint
        all_results = load_all_results(con, algo_name)
        if any(r["status"] == "success" for r in all_results):
            _save_excel(all_results, algo_name)
        else:
            print(f"  No successful results for {algo_name} — skipping Excel")

    con.close()

    # ── Step 2: comparisons ─────────────────────────────────────────────────
    print(f"\n{'=' * 70}")
    print("STEP 2 — Results Compare (each AutoML algo vs TabPFN)")
    print(f"{'=' * 70}")
    try:
        run_comparisons()
    except Exception as e:
        print(f"  Comparisons failed: {e}")
        traceback.print_exc()

    # ── Step 3: statistical tests ───────────────────────────────────────────
    print(f"\n{'=' * 70}")
    print("STEP 3 — Statistical Tests (all algorithms)")
    print(f"{'=' * 70}")
    try:
        run_stat_tests()
    except Exception as e:
        print(f"  Stat tests failed: {e}")
        traceback.print_exc()

    print(f"\n{'=' * 70}")
    print("PIPELINE COMPLETE")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
