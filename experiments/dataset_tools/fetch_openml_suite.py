"""
Pobiera zestaw zbiorów z OpenML i zapisuje go w układzie, którego oczekuje
experiments/run_agent.py oraz experiments/baselines/*.

Dla każdego zbioru powstaje:
    data/suites/<suite>/<nazwa>/<nazwa>.csv
    data/suites/<suite>/<nazwa>/config.yaml

Obsługiwane zestawy (z planu publikacji, sekcja B2):
    cc18   — OpenML-CC18,  study 99,  72 zadania klasyfikacyjne
    ctr23  — OpenML-CTR23, study 353, 35 zadań regresyjnych

Skrypt jest wznawialny: zbiór, który ma już csv i config.yaml, jest pomijany.

Użycie:
    python -m experiments.dataset_tools.fetch_openml_suite cc18
    python -m experiments.dataset_tools.fetch_openml_suite ctr23 --max-cells 5000000
    python -m experiments.dataset_tools.fetch_openml_suite cc18 --force
"""

import argparse
import re
import sys
import traceback
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mlagents.paths import SUITE_CC18, SUITE_CTR23

import openml

SUITES = {
    "cc18":  {"study": 99,  "dir": SUITE_CC18,  "task": "classification"},
    "ctr23": {"study": 353, "dir": SUITE_CTR23, "task": "regression"},
}

# Budżet iteracji pętli poprawy — ten sam co w mgr_26, żeby porównania były uczciwe.
MAX_ITERATIONS = 15

DESCRIPTION_LIMIT = 1500


def slugify(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name).strip("_")


def build_objective(task: str, dataset_name: str, target: str) -> str:
    """Cel w tej samej konwencji co configi mgr_26.

    Świadomie bez progu odcięcia ("stop condition") — protokół z planu (B3) zakłada
    identyczny budżet iteracji dla wszystkich systemów, więc pętla ma się kręcić do
    wyczerpania budżetu, a nie do trafienia w próg. Progi można dołożyć później przez
    dataset_tools/update_reference_metrics.py, gdy będą wyniki baseline'ów.
    """
    if task == "classification":
        return (
            f"I want to classify {dataset_name} using stratified 10-fold cross-validation "
            f"on a 67/33 training-test split, predicting the column '{target}'. "
            f"Include recall, precision, f1, and auc-roc metrics."
        )
    return (
        f"I want to predict the numeric column '{target}' in {dataset_name} using 10-fold "
        f"cross-validation on a 67/33 training-test split. "
        f"Report mse, mae and r2 metrics. The primary metric is mse and it must be minimized."
    )


def clean_description(raw: str | None) -> str:
    if not raw:
        return ""
    text = re.sub(r"\s+", " ", raw).strip()
    if len(text) > DESCRIPTION_LIMIT:
        text = text[:DESCRIPTION_LIMIT].rsplit(" ", 1)[0] + " ..."
    return text


def fetch_one(did: int, suite_dir: Path, task: str, force: bool, max_cells: int | None) -> dict:
    ds = openml.datasets.get_dataset(did, download_data=False, download_qualities=True,
                                     download_features_meta_data=True)
    name = slugify(ds.name)
    out_dir = suite_dir / name
    csv_path = out_dir / f"{name}.csv"
    cfg_path = out_dir / "config.yaml"

    if csv_path.exists() and cfg_path.exists() and not force:
        return {"name": name, "status": "skipped", "rows": None, "cols": None}

    q = ds.qualities or {}
    cells = (q.get("NumberOfInstances") or 0) * (q.get("NumberOfFeatures") or 0)
    if max_cells and cells and cells > max_cells:
        return {"name": name, "status": "too_big", "cells": int(cells)}

    df, _, _, _ = ds.get_data(dataset_format="dataframe")
    target = ds.default_target_attribute
    if target and target not in df.columns:
        target = None

    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)

    config = {
        "dataset_name": name,
        "dataset_path": f"{name}.csv",
        "target_column": target or df.columns[-1],
        "objective": build_objective(task, name, target or df.columns[-1]),
        "max_iterations": MAX_ITERATIONS,
        "reference_metrics": {},          # uzupełni update_reference_metrics.py po baseline'ach
        "dataset_description": clean_description(ds.description),
        # metadane pochodzenia — nieużywane przez runner, ale potrzebne w opisie metody
        "source": {
            "repository": "OpenML",
            "dataset_id": int(did),
            "openml_name": ds.name,
            "task_type": task,
        },
    }
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, allow_unicode=True, sort_keys=False, width=100)

    return {"name": name, "status": "ok", "rows": len(df), "cols": df.shape[1]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("suite", choices=sorted(SUITES))
    ap.add_argument("--force", action="store_true", help="pobierz ponownie mimo istniejących plików")
    ap.add_argument("--max-cells", type=int, default=None,
                    help="pomiń zbiory większe niż podana liczba komórek (wiersze x kolumny)")
    args = ap.parse_args()

    spec = SUITES[args.suite]
    suite_dir = spec["dir"]
    suite_dir.mkdir(parents=True, exist_ok=True)

    suite = openml.study.get_suite(spec["study"])
    tasks = openml.tasks.list_tasks(task_id=suite.tasks, output_format="dataframe")
    dids = sorted(set(int(d) for d in tasks["did"]))

    print(f"{args.suite}: {len(dids)} zbiorów -> {suite_dir}", flush=True)

    ok = skipped = failed = too_big = 0
    for i, did in enumerate(dids, 1):
        try:
            r = fetch_one(did, suite_dir, spec["task"], args.force, args.max_cells)
            if r["status"] == "ok":
                ok += 1
                print(f"[{i}/{len(dids)}] OK       {r['name']:<28} {r['rows']}x{r['cols']}", flush=True)
            elif r["status"] == "skipped":
                skipped += 1
                print(f"[{i}/{len(dids)}] JEST     {r['name']}", flush=True)
            else:
                too_big += 1
                print(f"[{i}/{len(dids)}] ZA DUŻY  {r['name']} ({r['cells']} komórek)", flush=True)
        except Exception as e:
            failed += 1
            print(f"[{i}/{len(dids)}] BŁĄD     did={did}: {type(e).__name__}: {e}", flush=True)
            traceback.print_exc()

    print(f"\n{args.suite}: pobrano {ok}, pominięto {skipped}, za duże {too_big}, błędy {failed}", flush=True)


if __name__ == "__main__":
    main()
