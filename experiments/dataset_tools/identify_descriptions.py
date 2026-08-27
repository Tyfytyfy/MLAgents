"""
Generates a dataset_description for each dataset in data/suites/mgr_26/
using an OpenAI LLM call with column names and a data sample,
then writes it into the config.yaml file.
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

SAMPLE_ROWS = 5


def get_description(client: OpenAI, dataset_name: str, columns: list[str], sample_rows: str, target_column: str | None) -> str:
    prompt = (
        f"Dataset: {dataset_name}\n"
        f"Columns: {columns}\n"
    )
    if target_column:
        prompt += f"Target column: {target_column}\n"
    prompt += (
        f"\nSample rows:\n{sample_rows}\n\n"
        "Write a concise but informative description of this dataset. Include:\n"
        "- What the dataset represents (domain, purpose)\n"
        "- A brief description of each feature/column\n"
        "- The number of features\n"
        "- What the target variable represents (if known)\n\n"
        "Reply with ONLY the description text, no headers or formatting prefixes."
    )

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=1000,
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

        # Skip if dataset_description is already filled
        if cfg.get("dataset_description"):
            print(f"  SKIP {item.name} — dataset_description already set")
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
            df = pd.read_csv(csv_path, nrows=SAMPLE_ROWS)
            columns = list(df.columns)
            sample_rows = df.to_string(index=False)
            target_column = cfg.get("target_column")

            description = get_description(client, cfg.get("dataset_name", item.name), columns, sample_rows, target_column)

            cfg["dataset_description"] = description

            with open(config_path, "w") as f:
                yaml.dump(cfg, f, default_flow_style=False, sort_keys=False, allow_unicode=True)

            print(f"  OK   {item.name} — description generated ({len(description)} chars)")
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
