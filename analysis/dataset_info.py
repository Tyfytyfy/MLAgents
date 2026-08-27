"""Print dataset name, row count, and feature count for all benchmark datasets."""

from pathlib import Path
import pandas as pd
import yaml

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlagents.paths import SUITE_MGR26

BENCHMARK_DIR = SUITE_MGR26


def main():
    configs = sorted(BENCHMARK_DIR.glob("*/config.yaml"))

    print(f"{'Dataset':<30} {'Rows':>8} {'Features':>10}")
    print("-" * 50)

    for config_path in configs:
        with open(config_path) as f:
            cfg = yaml.safe_load(f)

        dataset_name = cfg.get("dataset_name", config_path.parent.name)
        csv_filename = cfg.get("dataset_path")
        if not csv_filename:
            print(f"{dataset_name:<30} {'N/A':>8} {'N/A':>10}  (no dataset_path)")
            continue

        csv_path = config_path.parent / csv_filename
        if not csv_path.exists():
            print(f"{dataset_name:<30} {'N/A':>8} {'N/A':>10}  (file missing)")
            continue

        df = pd.read_csv(csv_path)
        target = cfg.get("target_column", "")
        feature_count = len(df.columns) - (1 if target in df.columns else 0)

        print(f"{dataset_name:<30} {len(df):>8} {feature_count:>10}")


if __name__ == "__main__":
    main()
