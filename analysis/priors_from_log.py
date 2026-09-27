"""Empirical Beta priors per controller action from every study run on disk.

For each successful iteration: requested action (strategy_log.jsonl), paired per-fold reward
against the incumbent (docs/czytaj/08_teoria.md §2), and a one-bit context - whether the incumbent's
model is tree-based (scaling/encoding then cannot matter) or scale-sensitive. Rewards are
mapped to [0,1] as Thompson does and a Beta prior is fitted per (context, action) by the
method of moments, shrunk toward Beta(1,1) by an effective sample size cap so the prior
informs the first few pulls without dominating a run.

Writes mlagents/control/priors.json and prints the table. Then a Monte-Carlo replay: with
per-action reward distributions taken from the log, how often does Thompson with these
priors pick each action over 8 iterations versus Thompson from Beta(1,1)?

Usage: python -m analysis.priors_from_log [--cap 6] [--replays 2000]
"""

import argparse
import collections
import glob
import json
from pathlib import Path

import numpy as np

from mlagents.control.base import STRATEGIES
from mlagents.control.reward import paired_reward
from mlagents.control.strategy_contract import model_family

OUT = Path("mlagents/control/priors.json")


def collect():
    rows = []   # (context, action, reward in [-1,1])
    for run in sorted(glob.glob("results/controller_study/2026*")):
        for sol in Path(run).glob("solutions/*/*/"):
            log = sol / "strategy_log.jsonl"
            if not log.exists():
                continue
            requested = {}
            for line in open(log, encoding="utf-8"):
                e = json.loads(line)
                if e.get("selected_strategy"):
                    requested[e["iteration"] + 1] = e["selected_strategy"]
            mets = {}
            for mf in sol.glob("metrics_iteration_*.json"):
                m = json.load(open(mf, encoding="utf-8"))
                folds = (m.get("metrics") or {}).get("folds") or []
                if m.get("status") == "success" and m["metrics"].get("accuracy") is not None and len(folds) == 10:
                    mets[int(mf.stem.rsplit("_", 1)[-1])] = m["metrics"]
            for it, a in requested.items():
                if it not in mets:
                    continue
                prev = [k for k in mets if k < it]
                if not prev:
                    continue
                best = max(prev, key=lambda k: mets[k]["accuracy"])
                codes = sorted(sol.glob(f"code_{best}_*.py"), key=lambda p: int(p.stem.split("_")[-1]))
                fam = model_family(codes[-1].read_text(encoding="utf-8")) if codes else "nieznany"
                ctx = "tree" if fam == "drzewiasty" else "scale_sensitive" if fam == "wrazliwy_na_skale" else "unknown"
                r, _ = paired_reward(mets[it]["accuracy"], mets[best]["accuracy"], mets[best]["accuracy"],
                                     current_folds=[f["accuracy"] for f in mets[it]["folds"]],
                                     best_folds=[f["accuracy"] for f in mets[best]["folds"]])
                rows.append((ctx, a, r))
    return rows


def fit_beta(values, cap: float):
    """Method of moments on [0,1] values; effective sample size capped at `cap` and floored at 1."""
    x = np.asarray(values, float)
    m, v = float(x.mean()), float(x.var(ddof=1)) if len(x) > 1 else 0.0
    if v <= 1e-9 or v >= m * (1 - m):
        n_eff = min(cap, len(x))
    else:
        n_eff = min(cap, m * (1 - m) / v - 1)
    n_eff = max(n_eff, 1.0)
    # mieszanka z Beta(1,1): prior = Beta(1 + n_eff*m, 1 + n_eff*(1-m))
    return 1 + n_eff * m, 1 + n_eff * (1 - m), len(x), m


def replay(priors: dict, dists: dict, actions, T=8, n=2000, seed=0):
    """Thompson with given priors against empirical per-action reward samples."""
    rng = np.random.default_rng(seed)
    counts = collections.Counter()
    total = 0.0
    for _ in range(n):
        a_ = np.array([priors.get(a, (1, 1))[0] for a in actions], float)
        b_ = np.array([priors.get(a, (1, 1))[1] for a in actions], float)
        for _t in range(T):
            i = int(np.argmax(rng.beta(a_, b_)))
            act = actions[i]
            pool = dists.get(act) or [0.0]
            r = float(rng.choice(pool))
            total += r
            counts[act] += 1
            z = (r + 1) / 2
            a_[i] += z; b_[i] += 1 - z
    return counts, total / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=float, default=6.0, help="max effective sample size of a prior")
    ap.add_argument("--replays", type=int, default=2000)
    args = ap.parse_args()

    rows = collect()
    print(f"{len(rows)} iterations with paired reward")
    by = collections.defaultdict(list)
    for ctx, a, r in rows:
        by[(ctx, a)].append((r + 1) / 2)
        by[("all", a)].append((r + 1) / 2)

    priors = {}
    print(f"\n{'context':<16}{'action':<20}{'n':>5}{'mean r01':>10}{'alpha':>8}{'beta':>8}")
    for (ctx, a), vals in sorted(by.items()):
        al, be, n_, m = fit_beta(vals, args.cap)
        priors.setdefault(ctx, {})[a] = [round(al, 3), round(be, 3)]
        print(f"{ctx:<16}{a:<20}{n_:>5}{m:>10.3f}{al:>8.2f}{be:>8.2f}")
    OUT.write_text(json.dumps(priors, indent=2), encoding="utf-8")
    print(f"\nwritten: {OUT}")

    # Monte-Carlo replay on the tree context (steel-like) with empirical reward pools
    dists = collections.defaultdict(list)
    for ctx, a, r in rows:
        if ctx == "tree":
            dists[a].append(r)
    acts = [a for a in STRATEGIES if a in dists]
    flat, mean_flat = replay({}, dists, acts, n=args.replays)
    informed, mean_inf = replay({a: tuple(priors["tree"][a]) for a in acts if a in priors.get("tree", {})},
                                dists, acts, n=args.replays)
    print(f"\nreplay (tree incumbent, T=8, {args.replays} runs): picks per run and mean reward per step")
    print(f"  {'action':<20}{'Beta(1,1)':>10}{'prior':>8}")
    for a in acts:
        print(f"  {a:<20}{flat[a] / args.replays:>10.2f}{informed[a] / args.replays:>8.2f}")
    print(f"  mean reward/step: flat {mean_flat / 8:+.3f}  prior {mean_inf / 8:+.3f}")


if __name__ == "__main__":
    main()
