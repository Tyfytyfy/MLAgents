"""
Wypełnia reference_metrics w configach zestawu na podstawie sondażu
analysis/suite_difficulty.py (las losowy, ten sam protokół ewaluacji co agent).

To jest zamiennik dla update_reference_metrics.py na czas, gdy dla danego zestawu
nie ma jeszcze wyników AutoML. Zachowuje tę samą regułę co oryginał: wartość
referencyjna = wynik baseline'u podbity o 10%, z sufitem 0,99 — czyli poprzeczka
jest ustawiona *powyżej* baseline'u, a nie na jego poziomie.

Gdy pojawią się prawdziwe wyniki AutoML dla zestawu, użyj update_reference_metrics.py —
nadpisze te wartości wynikami TabPFN / AutoGluon / FLAML.

Użycie:
    python -m experiments.dataset_tools.reference_from_probe cc18
    python -m experiments.dataset_tools.reference_from_probe cc18 --only cmc steel-plates-fault
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mlagents.paths import RESULTS_DIR, SUITE_CC18, SUITE_CTR23, SUITE_MGR26

SUITES = {"cc18": SUITE_CC18, "ctr23": SUITE_CTR23, "mgr_26": SUITE_MGR26}

BUMP = 1.10
CEILING = 0.99


def bump(val) -> float | None:
    """Ta sama reguła co update_reference_metrics.bump()."""
    if val is None or pd.isna(val):
        return None
    return min(round(float(val) * BUMP, 4), CEILING)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("suite", choices=sorted(SUITES))
    ap.add_argument("--source", default="probe", choices=["probe", "automl"],
                    help="probe = sondaż lasem losowym; automl = najlepszy wynik z checkpointu "
                         "AutoML (AutoGluon/FLAML/H2O/Optuna), zgodnie z update_reference_metrics.py")
    ap.add_argument("--probe", default=None, help="csv z sondażu (domyślnie results/<suite>_difficulty.csv)")
    ap.add_argument("--only", nargs="+", default=None, help="ogranicz do wskazanych zbiorów")
    args = ap.parse_args()

    suite_dir = SUITES[args.suite]
    probe_path = Path(args.probe) if args.probe else RESULTS_DIR / f"{args.suite}_difficulty.csv"

    if args.source == "automl":
        import sqlite3
        from mlagents.paths import AUTOML_CHECKPOINT
        con = sqlite3.connect(AUTOML_CHECKPOINT)
        rows = con.execute("SELECT dataset, MAX(accuracy) FROM results "
                           "WHERE status='success' AND accuracy IS NOT NULL "
                           "GROUP BY dataset").fetchall()
        probe = pd.DataFrame(rows, columns=["dataset", "rf_accuracy"]).set_index("dataset")
        probe_path = AUTOML_CHECKPOINT
        print(f"źródło: najlepszy wynik AutoML z {AUTOML_CHECKPOINT.name} ({len(probe)} zbiorów)")
    else:
        if not probe_path.exists():
            raise FileNotFoundError(f"Brak sondażu: {probe_path}. Uruchom najpierw "
                                    f"python -m analysis.suite_difficulty {args.suite}")
        probe = pd.read_csv(probe_path).set_index("dataset")
    updated = skipped = 0

    for item in sorted(suite_dir.iterdir()):
        if not item.is_dir():
            continue
        cfg_path = item / "config.yaml"
        if not cfg_path.exists():
            continue
        if args.only and item.name not in args.only:
            continue
        if item.name not in probe.index:
            print(f"  SKIP {item.name} — brak w sondażu")
            skipped += 1
            continue

        acc = probe.loc[item.name, "rf_accuracy"]
        if pd.isna(acc):
            print(f"  SKIP {item.name} — sondaż nie policzył accuracy")
            skipped += 1
            continue

        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        cfg["reference_metrics"] = {"accuracy": bump(acc)}
        src = "best_automl" if args.source == "automl" else "random_forest_probe"
        cfg["reference_source"] = f"{src} ({probe_path.name}), x{BUMP} cap {CEILING}"
        yaml.safe_dump(cfg, open(cfg_path, "w", encoding="utf-8"),
                       allow_unicode=True, sort_keys=False, width=100)
        print(f"  {item.name:34} baseline={acc:.4f} -> poprzeczka={bump(acc):.4f}")
        updated += 1

    print(f"\nZaktualizowano {updated}, pominięto {skipped}")


if __name__ == "__main__":
    main()
