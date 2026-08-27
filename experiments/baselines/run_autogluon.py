import time
import traceback
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import LabelEncoder
from autogluon.tabular import TabularPredictor

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mlagents.paths import AUTOML_TABLES_DIR, SUITE_MGR26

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


def run_autogluon(cfg: dict) -> dict:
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

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.33, random_state=42, stratify=y
    )

    print(f"  {name}: {df.shape[0]} rows, {X.shape[1]} features, {n_classes} classes")

    # Recombine for AutoGluon (it expects a single DataFrame with the label column)
    train_data = X_train.copy()
    train_data[target_col] = y_train.values
    test_data = X_test.copy()
    test_data[target_col] = y_test.values

    start = time.time()
    predictor = TabularPredictor(
        label=target_col,
        eval_metric="accuracy",
        verbosity=1,
    ).fit(
        train_data,
        presets="best_quality",
        time_limit=300,
    )
    y_pred = predictor.predict(test_data.drop(columns=[target_col]))
    y_proba = predictor.predict_proba(test_data.drop(columns=[target_col]))
    elapsed = time.time() - start

    accuracy = accuracy_score(y_test, y_pred)
    avg = "binary" if is_binary else "weighted"
    precision = precision_score(y_test, y_pred, average=avg, zero_division=0)
    recall = recall_score(y_test, y_pred, average=avg, zero_division=0)

    try:
        if is_binary:
            roc_auc = roc_auc_score(y_test, y_proba.iloc[:, 1])
        else:
            roc_auc = roc_auc_score(y_test, y_proba, multi_class="ovr", average="weighted")
    except ValueError:
        roc_auc = None

    return {
        "dataset": cfg["dataset_name"],
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "execution_time_s": round(elapsed, 2),
        "status": "success",
    }


def main():
    only = None  # e.g. ["circles_100", "breast_cancer"]

    print("=" * 60)
    print("AutoGluon BENCHMARK RUNNER")
    print("=" * 60)

    configs = find_configs(BENCHMARK_DIR, only=only)
    if not configs:
        print(f"\nNo configs found in {BENCHMARK_DIR}/")
        return

    print(f"\nRunning {len(configs)} dataset(s)\n")

    results = []
    for cfg in configs:
        name = cfg["_name"]
        print(f"\n--- {name} ---")
        try:
            result = run_autogluon(cfg)
        except Exception as e:
            print(f"  ERROR: {e}")
            traceback.print_exc()
            result = {"dataset": cfg["dataset_name"], "status": "error", "error": str(e)}
        results.append(result)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = RESULTS_DIR / f"autogluon_results_{timestamp}.csv"

    df_results = pd.DataFrame(results)
    df_results.to_csv(out_path, index=False)

    print(f"\n{'='*60}")
    print("RESULTS")
    print(f"{'='*60}")
    print(df_results.to_string(index=False))
    print(f"\nSaved to: {out_path}")


if __name__ == "__main__":
    main()
