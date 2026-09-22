"""Anonymized copy of a suite dataset - the control for memorised domain knowledge.

Measured motivation: on balance-scale the generator wrote
`torque_diff = left-weight * left-distance - right-weight * right-distance`
(the law of the lever) and reached 1.000 in a single iteration. That feature exists in no
search space, but balance-scale is a textbook dataset whose rule is printed in its own
description - so we cannot tell whether the model *derived* it from the columns or
*recalled* it from training. The anonymized copy removes every semantic handle:

  columns   -> col_1..col_n (order shuffled, deterministically by seed)
  target    -> target, classes relabelled class_0..class_k
  config    -> dataset_name masked, dataset_description emptied, objective rewritten
               without the dataset's name

Everything else (rows, values, folds, protocol) is identical, so the difference in the
final score is the contribution of semantics alone.

Usage: python -m analysis.anonymize_dataset balance-scale vehicle [--seed 0]
"""

import argparse
import hashlib
import re
import shutil
from pathlib import Path

import pandas as pd
import yaml

SUITE = Path("data/suites/cc18")
SUFFIX = "_anon"


def anonymize(name: str, seed: int = 0) -> Path:
    src = SUITE / name
    cfg = yaml.safe_load(open(src / "config.yaml", encoding="utf-8"))
    df = pd.read_csv(src / cfg["dataset_path"])
    target = cfg["target_column"]

    feats = [c for c in df.columns if c != target]
    # deterministyczna kolejnosc: hash nazwy + ziarno, zeby kolejnosc nie niosla informacji
    order = sorted(feats, key=lambda c: hashlib.md5(f"{seed}:{c}".encode()).hexdigest())
    mapping = {c: f"col_{i + 1}" for i, c in enumerate(order)}
    classes = sorted(df[target].astype(str).unique())
    class_map = {c: f"class_{i}" for i, c in enumerate(classes)}

    out_name = name + SUFFIX
    dst = SUITE / out_name
    dst.mkdir(parents=True, exist_ok=True)
    new = df[order + [target]].rename(columns=mapping)
    new["target"] = df[target].astype(str).map(class_map)
    new = new.drop(columns=[target]) if target != "target" else new
    new.to_csv(dst / f"{out_name}.csv", index=False)

    # cel bez nazwy zbioru i bez slow, ktore moglyby go zdradzic
    objective = re.sub(re.escape(cfg["dataset_name"]), "this dataset", cfg["objective"], flags=re.I)
    objective = re.sub(r"\b" + re.escape(name.replace("-", r"[- ]?")) + r"\b", "this dataset", objective, flags=re.I)

    out_cfg = {
        "dataset_name": out_name,
        "dataset_path": f"{out_name}.csv",
        "target_column": "target",
        "objective": objective,
        "max_iterations": cfg.get("max_iterations", 10),
        "reference_metrics": cfg.get("reference_metrics", {}),
        "dataset_description": "",          # zadnej semantyki
        "source": {"anonymized_from": name, "seed": seed,
                   "note": "columns renamed and shuffled, classes relabelled, description removed"},
    }
    yaml.safe_dump(out_cfg, open(dst / "config.yaml", "w", encoding="utf-8"), allow_unicode=True, sort_keys=False)
    # mapowanie trzymamy poza katalogiem zbioru, zeby zaden agent go nie zobaczyl
    keys = Path("results/anonymization_keys"); keys.mkdir(parents=True, exist_ok=True)
    yaml.safe_dump({"dataset": name, "seed": seed, "columns": mapping, "classes": class_map},
                   open(keys / f"{out_name}.yaml", "w", encoding="utf-8"), allow_unicode=True)
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="+")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    for name in args.datasets:
        dst = SUITE / (name + SUFFIX)
        if dst.exists() and not args.force:
            print(f"{dst} juz istnieje (--force nadpisze)")
            continue
        if dst.exists():
            shutil.rmtree(dst)
        out = anonymize(name, args.seed)
        cfg = yaml.safe_load(open(out / "config.yaml", encoding="utf-8"))
        df = pd.read_csv(out / cfg["dataset_path"])
        print(f"{name} -> {out.name}: {df.shape[0]} wierszy, {df.shape[1] - 1} kolumn "
              f"({', '.join(list(df.columns)[:4])}...), cel '{cfg['objective'][:70]}...'")


if __name__ == "__main__":
    main()
