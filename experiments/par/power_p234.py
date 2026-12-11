"""Moc P2–P4 (par_automation/protokol_v2.md §5.4, dodatek B.2), liczona przed rodziną B.

Dane syntetyczne o parametrach z M: losujemy ze zwracaniem przebiegi z M (przekątna planista = wykonawca, bez
nieudanych planów) w liczbie równej R (84 przebiegi z kodem) i stosujemy te same funkcje testów co w analyze_par.py.
Efekt regulujemy:
- P2: przesunięcie nachyleń b_i do zadanej średniej (rozrzut b_i z M bez zmian);
- P3: z prawdopodobieństwem q kolejność wartości w przebiegu jest tasowana (q = 0 to pełny efekt z M, q = 0,5 to
  mniej więcej połowa nadwyżki rekordów);
- P4: z prawdopodobieństwem q etykieta akcji w rundzie jest losowana z etykiet tego przebiegu (osłabienie zależności).

    python -m experiments.par.power_p234 --dir /app/results/par/analysis/M --json power_p234.json
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.par import analyze_par as ap

SEED = 20261212


def _runs_m(d: Path):
    runs = [r for r in ap._load(d, "runs.jsonl") if not r["plan_failed"] and r["key"][0] == r["key"][1]]
    for r in runs:
        r["working"] = {int(k): v for k, v in r["working"].items()}
        r["acc_by_round"] = {int(k): v for k, v in r["acc_by_round"].items()}
    rounds = defaultdict(list)
    for x in ap._load(d, "rounds.jsonl"):
        if x["key"][0] == x["key"][1]:
            rounds[tuple(x["key"])].append(x)
    return runs, rounds


def power_p2(runs, rng, n, nsim, means):
    # nachylenia z M; symulacja: losowanie b_i ze zwracaniem, przesunięcie do zadanej średniej, sign-flip (b + δ)
    b = []
    for r in runs:
        ks = [k for k in range(1, 8) if k < max(r["iterations_done"], 1)]
        if len(ks) >= 2:
            b.append(float(np.polyfit(ks, [float(r["working"][k]) for k in ks], 1)[0]))
    b = np.array(b)
    out = {"n_M": len(b), "srednia_M": float(b.mean()), "sd_M": float(b.std(ddof=1)), "moc": {}}
    for mu in means:
        hit = 0
        for _ in range(nsim):
            s = rng.choice(b, n) - b.mean() + mu
            hit += ap.signflip(s + 0.01, rng, nperm=ap.NPERM) <= 0.0167
        out["moc"][f"{mu:+.3f}"] = hit / nsim
    return out


def _shuffle_runs(runs, rng, q):
    out = []
    for r in runs:
        r2 = dict(r)
        if rng.random() < q:
            ks = sorted(r["acc_by_round"])
            vals = rng.permutation([r["acc_by_round"][k] for k in ks])
            r2["acc_by_round"] = dict(zip(ks, vals))
        out.append(r2)
    return out


def power_p3(runs, rng, n, nsim, qs):
    out = {"moc": {}}
    for q in qs:
        hit = 0
        for _ in range(nsim):
            s = [runs[i] for i in rng.integers(0, len(runs), n)]
            hit += ap.p3(_shuffle_runs(s, rng, q), rng)["p"] <= 0.0167
        out["moc"][f"q={q}"] = hit / nsim
    return out


def power_p4(runs, rounds, rng, n, nsim, qs):
    keys = [tuple(r["key"]) for r in runs]
    out = {"moc": {}}
    for q in qs:
        hit = 0
        for _ in range(nsim):
            xs = []
            for j, i in enumerate(rng.integers(0, len(keys), n)):
                rr = rounds[keys[i]]
                labs = [x["requested"] for x in rr]
                for x in rr:
                    x2 = dict(x, key=list(keys[i]) + [j])      # osobny przebieg przy powtórnym wylosowaniu
                    if rng.random() < q:
                        x2["requested"] = labs[rng.integers(0, len(labs))]
                    xs.append(x2)
            hit += ap.p4(xs, rng)["p"] <= 0.0167
        out["moc"][f"q={q}"] = hit / nsim
    return out


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--dir", required=True)
    a.add_argument("--json", required=True)
    a.add_argument("--n", type=int, default=84)
    a.add_argument("--nsim", type=int, default=200)
    a.add_argument("--nperm", type=int, default=499)
    args = a.parse_args()
    ap.NPERM = args.nperm
    rng = np.random.default_rng(SEED)
    runs, rounds = _runs_m(Path(args.dir))
    res = {"n_R": args.n, "nsim": args.nsim, "nperm": args.nperm, "prog": "0,0167 (najostrzejszy próg Holma)",
           "P2": power_p2(runs, rng, args.n, args.nsim, [0.0, -0.005, 0.005]),
           "P3": power_p3(runs, rng, args.n, args.nsim, [0.0, 0.5, 0.75]),
           "P4": power_p4(runs, rounds, rng, args.n, args.nsim, [0.0, 0.5, 0.75])}
    Path(args.json).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
