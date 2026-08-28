"""
Generates an objective for each dataset in a suite, based on reference_metrics accuracy.

Użycie:
    python -m experiments.dataset_tools.generate_objectives              # mgr_26, tylko puste
    python -m experiments.dataset_tools.generate_objectives cc18 --force # cc18, nadpisz istniejące
"""

import argparse
from pathlib import Path

import yaml

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mlagents.paths import SUITE_CC18, SUITE_CTR23, SUITE_MGR26

SUITES = {"cc18": SUITE_CC18, "ctr23": SUITE_CTR23, "mgr_26": SUITE_MGR26}
BENCHMARK_DIR = SUITE_MGR26


def build_objective(dataset_name: str, accuracy: float) -> str:
    pct = int(accuracy * 100)
    return (
        # Jeden protokół, nie dwa. Poprzednie sformułowanie żądało jednocześnie
        # 10-krotnej walidacji krzyżowej I podziału 67/33 — wykluczających się
        # protokołów. LLM rozstrzygał tę sprzeczność w każdej iteracji inaczej,
        # przez co 64% wygenerowanych plików raportowało liczby nieporównywalne.
        f"I want to classify {dataset_name} using stratified 10-fold cross-validation. "
        f"Include recall, precision, f1, and auc-roc metrics. "
        f"Accuracy of {pct}% is your stop condition; if it is achieved, stop workflow."
    )


def main():
    global BENCHMARK_DIR
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("suite", nargs="?", default="mgr_26", choices=sorted(SUITES))
    ap.add_argument("--force", action="store_true",
                    help="nadpisz cel także wtedy, gdy już istnieje")
    args = ap.parse_args()
    BENCHMARK_DIR = SUITES[args.suite]
    print(f"zestaw: {args.suite} -> {BENCHMARK_DIR}")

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

        # Skip if objective is already filled
        if cfg.get("objective") and not args.force:
            print(f"  SKIP {item.name} — objective already set")
            configs_skipped += 1
            continue

        ref = cfg.get("reference_metrics") or {}
        accuracy = ref.get("accuracy")

        if accuracy is None:
            print(f"  SKIP {item.name} — no reference accuracy")
            configs_skipped += 1
            continue

        try:
            objective = build_objective(cfg.get("dataset_name", item.name), float(accuracy))
            cfg["objective"] = objective

            with open(config_path, "w") as f:
                yaml.dump(cfg, f, default_flow_style=False, sort_keys=False, allow_unicode=True)

            print(f"  OK   {item.name} — objective set (accuracy target: {int(float(accuracy)*100)}%)")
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
