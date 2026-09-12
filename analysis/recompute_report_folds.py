"""
Przeliczenie ISTNIEJĄCYCH wyników na foldach raportowych.

Każdy dotychczasowy wynik powstał z selekcji na foldach seed=42 i został zaraportowany
z tych samych foldów. Ten skrypt bierze najlepszy pipeline z każdego przebiegu i liczy
go na pięciu seedach raportowych — tak samo jak baseline'y. Dopiero wtedy tabela
porównawcza jest uczciwa.

Użycie:
    python -m analysis.recompute_report_folds
    python -m analysis.recompute_report_folds --runs 20260829_212308 20260829_212311
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlagents.codegen.report_eval import REPORT_SEEDS, report_eval
from mlagents.paths import RESULTS_DIR, SUITE_CC18

RUNS = {
    "20260829_001705": "pętla, bez sondy",
    "20260829_132014": "pętla + sonda (sprzeczny prompt)",
    "20260829_171702": "pętla + sonda, kontroler losowy",
    "20260829_212308": "SMAC",
    "20260829_212311": "pętla + sonda naprawiona",
}


def best_code(run_dir: Path, dataset: str, seed: int) -> tuple[Path | None, float | None]:
    d = run_dir / "solutions" / f"*_seed{seed}" / dataset
    cands = list(run_dir.glob(f"solutions/*_seed{seed}/{dataset}"))
    if not cands:
        return None, None
    d = cands[0]
    best, best_it = None, None
    for mf in d.glob("metrics_iteration_*.json"):
        j = json.load(open(mf))
        a = j.get("metrics", {}).get("accuracy")
        if j.get("status") == "success" and isinstance(a, (int, float)) and (best is None or a > best):
            best, best_it = a, int(mf.stem.split("_")[-1])
    if best_it is None:
        return None, None
    files = sorted(d.glob(f"code_{best_it}_*.py"))
    return (files[-1] if files else None), best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=list(RUNS))
    args = ap.parse_args()

    rows = []
    for run in args.runs:
        run_dir = RESULTS_DIR / "controller_study" / run
        if not run_dir.exists():
            print(f"pomijam {run}: brak katalogu"); continue
        f = list(run_dir.glob("runs_*.jsonl"))
        recs = [json.loads(l) for l in f[0].read_text().splitlines() if l.strip()] if f else []
        for r in recs:
            ds, seed = r.get("dataset"), r.get("seed")
            if r.get("best_value") is None:
                continue
            code_path, sel = best_code(run_dir, ds, seed)
            if not code_path:
                continue
            cfg = yaml.safe_load((SUITE_CC18 / ds / "config.yaml").read_text())
            csv = next((SUITE_CC18 / ds).glob("*.csv"))
            t0 = time.time()
            try:
                rep = report_eval(code_path.read_text(errors="replace"), str(csv))
            except ValueError as e:
                print(f"  {RUNS.get(run, run):34} {ds:20} seed{seed}  POMINIĘTE: {e}")
                continue
            rows.append({"run": run, "variant": RUNS.get(run, run), "dataset": ds, "seed": seed,
                         "selection": sel, **{k: v for k, v in rep.items() if k != "report_scores"}})
            print(f"  {RUNS.get(run, run):34} {ds:20} seed{seed}  selekcja {sel:.4f}  "
                  f"raport {rep['report_mean']:.4f} ±{rep['report_std']:.4f}  "
                  f"({rep['report_mean'] - sel:+.4f}, {time.time() - t0:.0f}s)", flush=True)

    df = pd.DataFrame(rows)
    out = RESULTS_DIR / "report_folds.csv"
    df.to_csv(out, index=False)
    print("\n=== ZAWYŻENIE PRZEZ SELEKCJĘ (selekcja − raport) ===")
    df["bias"] = df.selection - df.report_mean
    print(df.groupby("variant").bias.agg(["mean", "max", "count"]).to_string(float_format=lambda x: f"{x:+.4f}"))
    print("\n=== WYNIKI RAPORTOWE (średnia po seedach) ===")
    print(df.pivot_table(index="dataset", columns="variant", values="report_mean", aggfunc="mean")
            .to_string(float_format=lambda x: f"{x:.4f}"))
    print(f"\nZapisano: {out}")


if __name__ == "__main__":
    main()
