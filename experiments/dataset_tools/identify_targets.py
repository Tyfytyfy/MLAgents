"""
Identifies the target column for each dataset in data/suites/mgr_26/
using an OpenAI LLM call, then writes it into the config.yaml file.
"""

import os
from pathlib import Path

import pandas as pd
import yaml
from dotenv import load_dotenv
from openai import OpenAI

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mlagents.paths import ENV_FILE, SUITE_MGR26

load_dotenv(ENV_FILE)

BENCHMARK_DIR = SUITE_MGR26


def get_target_column(client: OpenAI, dataset_name: str, columns: list[str], sample_rows: str) -> str:
    prompt = (
        f"Dataset: {dataset_name}\n"
        f"Columns: {columns}\n\n"
        f"Sample rows:\n{sample_rows}\n\n"
        "Which column is the classification target (label) column? "
        "Reply with ONLY the exact column name, nothing else."
    )

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=50,
    )

    return response.choices[0].message.content.strip()


def main():
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    configs_updated = 0
    configs_skipped = 0
    errors = []

    for item in sorted(BENCHMARK_DIR.iterdir()):
        if not item.is_dir():
            continue
        config_path = item / "config.yaml"
        if not config_path.exists():
            continue

        with open(config_path) as f:
            cfg = yaml.safe_load(f)

        # Skip if target_column is already filled
        if cfg.get("target_column"):
            print(f"  SKIP {item.name} — target_column already set: {cfg['target_column']}")
            configs_skipped += 1
            continue

        # Find the CSV
        raw_path = Path(cfg["dataset_path"])
        csv_path = raw_path if raw_path.is_absolute() else item / raw_path
        if not csv_path.exists():
            print(f"  SKIP {item.name} — CSV not found: {csv_path}")
            configs_skipped += 1
            continue

        try:
            df = pd.read_csv(csv_path, nrows=5)
            columns = list(df.columns)
            sample_rows = df.head(3).to_string(index=False)

            target = get_target_column(client, cfg.get("dataset_name", item.name), columns, sample_rows)

            # Validate that the returned column actually exists
            if target not in columns:
                print(f"  WARN {item.name} — LLM returned '{target}' which is not in columns, falling back to last column")
                target = columns[-1]

            cfg["target_column"] = target

            with open(config_path, "w") as f:
                yaml.dump(cfg, f, default_flow_style=False, sort_keys=False, allow_unicode=True)

            print(f"  OK   {item.name} — target_column: {target}")
            configs_updated += 1

        except Exception as e:
            print(f"  ERR  {item.name} — {e}")
            errors.append((item.name, str(e)))

    print(f"\n{'='*60}")
    print(f"Done: {configs_updated} updated, {configs_skipped} skipped, {len(errors)} errors")
    if errors:
        for name, err in errors:
            print(f"  {name}: {err}")


if __name__ == "__main__":
    main()
