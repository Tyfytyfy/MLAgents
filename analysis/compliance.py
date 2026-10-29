"""Executed vs requested action - the empirical side of docs/czytaj/08_teoria.md §3.

For every study run on disk: the controller's requested action a_t (strategy_log.jsonl,
entry of iteration t-1 selects the action executed at iteration t) versus what actually
changed in the code between iteration t-1 and t (config fingerprint fields). Reports
compliance epsilon per arm and, for the non-compliant iterations, the distribution of the
executed action given the requested one (Assumption A: does it depend on the request?).

Usage: python -m analysis.compliance [--runs results/controller_study/2026*]
"""

import argparse
import collections
import glob
import json
from pathlib import Path

# executed_actions i FIELD_TO_STRATEGY mieszkaja w mlagents: ta sama funkcja liczy zgodnosc
# w logu przebiegu (mlagents/control/compliance_log.py) i tutaj, wiec nie moga sie rozjechac
from mlagents.control.strategy_contract import FIELD_TO_STRATEGY, executed_actions  # noqa: F401


def last_code(sol_dir: Path, it: int) -> str | None:
    codes = sorted(sol_dir.glob(f"code_{it}_*.py"), key=lambda p: int(p.stem.split("_")[-1]))
    return codes[-1].read_text(encoding="utf-8") if codes else None


def analyse(run_dirs):
    per_arm = collections.defaultdict(lambda: [0, 0])          # arm -> [compliant, total]
    mis = collections.defaultdict(collections.Counter)        # requested -> Counter(executed)
    per_run = []
    for run in run_dirs:
        for sol in sorted(Path(run).glob("solutions/*/*/")):
            log = sol / "strategy_log.jsonl"
            if not log.exists():
                continue
            arm = sol.parent.name.rsplit("_seed", 1)[0]
            requested = {}
            for line in open(log, encoding="utf-8"):
                e = json.loads(line)
                if e.get("selected_strategy"):
                    requested[e["iteration"] + 1] = e["selected_strategy"]
            # punkt odniesienia = lider (najlepszy udany kod do iteracji t-1), bo od niego
            # startuje generator; porownanie z poprzednia iteracja mylilo powrot do lidera
            # ze zmiana modelu
            acc_of = {}
            for mf in sol.glob("metrics_iteration_*.json"):
                m = json.load(open(mf, encoding="utf-8"))
                if m.get("status") == "success" and (m.get("metrics") or {}).get("accuracy") is not None:
                    acc_of[int(mf.stem.rsplit("_", 1)[-1])] = m["metrics"]["accuracy"]
            ok = tot = 0
            for it, a in sorted(requested.items()):
                done = [k for k in acc_of if k < it]
                best_it = max(done, key=lambda k: acc_of[k]) if done else it - 1
                before, after = last_code(sol, best_it), last_code(sol, it)
                if not before or not after:
                    continue
                execd = executed_actions(before, after)
                tot += 1
                if a in execd:
                    ok += 1
                else:
                    mis[a][",".join(sorted(execd)) or "nothing"] += 1
            if tot:
                per_arm[arm][0] += ok; per_arm[arm][1] += tot
                per_run.append((Path(run).name, arm, sol.name, ok, tot))
    return per_arm, mis, per_run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=sorted(glob.glob("results/controller_study/2026*")))
    args = ap.parse_args()
    per_arm, mis, per_run = analyse(args.runs)
    print("compliance epsilon per arm (requested action present among executed changes):")
    for arm, (ok, tot) in sorted(per_arm.items()):
        print(f"  {arm:<20} {ok:>3}/{tot:<3} = {ok / tot:.2f}")
    print("\nnon-compliant iterations: executed given requested (Assumption A check):")
    for a, cnt in sorted(mis.items()):
        n = sum(cnt.values())
        top = ", ".join(f"{k} {v / n:.0%}" for k, v in cnt.most_common(4))
        print(f"  requested {a:<20} n={n:<4} executed: {top}")
    # pooled distribution of executed action across all requests
    pooled = collections.Counter()
    for cnt in mis.values():
        pooled.update(cnt)
    n = sum(pooled.values())
    if n:
        print("\npooled executed distribution when non-compliant:")
        print("  " + ", ".join(f"{k} {v / n:.0%}" for k, v in pooled.most_common(6)))


if __name__ == "__main__":
    main()
