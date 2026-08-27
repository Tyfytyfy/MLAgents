import glob
import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mlagents.paths import (AUTOML_TABLES_DIR, SUITE_CC18, SUITE_CTR23,
                            SUITE_EXCLUDED, SUITE_MGR26)

import argparse as _ap
_p = _ap.ArgumentParser(add_help=False)
_p.add_argument("--suite", default="mgr_26", choices=["cc18", "ctr23", "mgr_26"])
_p.add_argument("--only", nargs="+", default=None)
_p.add_argument("--no-exclude", action="store_true",
                help="nie przenoś zbiorów z błędem do _excluded")
_cli, _ = _p.parse_known_args()
_SUITES = {"cc18": SUITE_CC18, "ctr23": SUITE_CTR23, "mgr_26": SUITE_MGR26}

RESULTS_DIR = AUTOML_TABLES_DIR
BENCHMARK_DIR = _SUITES[_cli.suite]
BENCHMARK_DIR_2 = SUITE_EXCLUDED


def find_latest_file(pattern: str) -> Path | None:
    files = sorted(glob.glob(str(RESULTS_DIR / pattern)))
    return Path(files[-1]) if files else None


def bump(val):
    if val is None or pd.isna(val):
        return None
    boosted = round(float(val) * 1.10, 4)
    return min(boosted, 0.99)


def update_configs(success_df: pd.DataFrame):
    for _, row in success_df.iterrows():
        if _cli.only and row['dataset'] not in _cli.only:
            continue
        config_path = BENCHMARK_DIR / row["dataset"] / "config.yaml"
        if not config_path.exists():
            print(f"  SKIP: {config_path} not found")
            continue

        with open(config_path) as f:
            cfg = yaml.safe_load(f)

        cfg["reference_metrics"] = {
            "accuracy": bump(row["accuracy"]),
            "recall": bump(row["recall"]),
            "precision": bump(row["precision"]),
            "auc_roc": bump(row["roc_auc"]),
        }

        with open(config_path, "w") as f:
            yaml.dump(cfg, f, default_flow_style=False, sort_keys=False, allow_unicode=True)

        print(f"  Updated: {row['dataset']} (accuracy: {row['accuracy']})")


def move_error_datasets(error_df: pd.DataFrame):
    BENCHMARK_DIR_2.mkdir(parents=True, exist_ok=True)
    for _, row in error_df.iterrows():
        ds = row["dataset"]
        src = BENCHMARK_DIR / ds
        dst = BENCHMARK_DIR_2 / ds
        if not src.exists():
            print(f"  SKIP: {src} not found")
            continue
        if dst.exists():
            print(f"  SKIP: {dst} already exists")
            continue
        shutil.move(str(src), str(dst))
        print(f"  Moved: {ds} -> data/suites/_excluded/  (error: {row.get('error', 'unknown')})")


def main():
    print("=" * 60)
    print("UPDATE REFERENCE METRICS (TabPFN)")
    print("=" * 60)

    tabpfn_path = find_latest_file("tabpfn_results_*.csv")

    if not tabpfn_path:
        print("No TabPFN result files found in", RESULTS_DIR)
        return

    print(f"TabPFN results: {tabpfn_path.name}")
    df = pd.read_csv(tabpfn_path)

    success_df = df[df["status"] == "success"].copy()
    error_df = df[df["status"] != "success"].copy()

    print(f"  {len(success_df)} successful, {len(error_df)} errored\n")

    # Save successful metrics CSV
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = RESULTS_DIR / f"best_metrics_{timestamp}.csv"
    save_df = success_df[["dataset", "accuracy", "precision", "recall", "roc_auc"]].copy()
    save_df = save_df.rename(columns={"roc_auc": "auc_roc"})
    save_df.to_csv(out_path, index=False)
    print(f"Saved best metrics to: {out_path}\n")
    print(save_df.to_string(index=False))

    # Update configs for successful datasets
    print(f"\nUpdating config.yaml files...\n")
    update_configs(success_df)

    # Move errored datasets to data/suites/_excluded
    if len(error_df) > 0 and not _cli.no_exclude:
        print(f"\nMoving {len(error_df)} errored dataset(s) to data/suites/_excluded/...\n")
        move_error_datasets(error_df)

    print(f"\nDone!")


if __name__ == "__main__":
    main()
