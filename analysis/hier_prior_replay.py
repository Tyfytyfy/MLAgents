"""Czy prior hierarchiczny zastapi faze pokrycia? Replay offline na zalogowanych nagrodach.

Faza pokrycia wymusza po jednym pociagnieciu kazdej akcji. Przy K=9 i T=10 to nie jest
algorytm bandytowy, tylko wyliczanie po kolei: gwarantowany koszt rowny sumie luk do
najlepszej akcji, a granice Thompsona sa w rezimie T≈K puste. Pokrycie mierzylo sie jednak
LEPIEJ, bo wynik przebiegu to max_t value_t, a nie suma nagrod — Thompson uczy sie sredniej
i tlumi akcje o ciezkim ogonie (ALGORITHM_SELECTION: 2. najgorsza srednia, najwyzsze E[r|r>0]).

Alternatywa z istniejacej teorii: hierarchiczny (meta) Thompson — prior uczony MIEDZY
zbiorami, nie wewnatrz przebiegu (Kveton i in. ICML 2021; Hong i in. AISTATS 2022).
Model:  r_{d,a} = mu_a + b_{d,a} + eps,  b_{d,a} ~ N(0, tau^2),  eps ~ N(0, sigma_a^2).
tau^2 (DerSimonian-Laird) SAM wyznacza sile prioru: n_eff = mu(1-mu)/tau^2 - 1. Nie ma
arbitralnego cap=6, ktory zepsul poprzedni test prioru z dziennika.

Kazdy zbior oceniany priorem dopasowanym BEZ niego (leave-one-dataset-out) — inaczej test
jest bezwartosciowy. Nagrody losowane z empirycznej puli TEGO zbioru, wiec przestawianie
sie akcji miedzy zbiorami jest zachowane (czego stary replay w priors_from_log nie robil).

Uzycie: python -m analysis.hier_prior_replay [--replays 4000] [--min-actions 4]
"""

import argparse
import collections
import glob
import json
from pathlib import Path

import numpy as np

from mlagents.control.base import STRATEGIES
from mlagents.control.reward import paired_reward


def collect():
    """(dataset, action, reward) z kazdego przebiegu na dysku. Jak priors_from_log.collect,
    ale zachowuje tozsamosc zbioru — to ona nosi efekt, ktory mierzymy."""
    rows = []
    for run in sorted(glob.glob("results/controller_study/2026*")):
        for sol in Path(run).glob("solutions/*/*/"):
            log = sol / "strategy_log.jsonl"
            if not log.exists():
                continue
            dataset = sol.name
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
                r, _ = paired_reward(mets[it]["accuracy"], mets[best]["accuracy"], mets[best]["accuracy"],
                                     current_folds=[f["accuracy"] for f in mets[it]["folds"]],
                                     best_folds=[f["accuracy"] for f in mets[best]["folds"]])
                rows.append((dataset, a, r))
    return rows


def hier_fit(per_dataset: dict[str, list[float]]) -> tuple[float, float, float]:
    """Empiryczny Bayes dla jednej akcji. per_dataset: zbior -> nagrody w [0,1].

    Zwraca (mu, tau2, sigma2): srednia miedzy zbiorami, wariancja miedzyzbiorowa
    (DerSimonian-Laird) i zlaczona wariancja wewnatrzzbiorowa.
    """
    means, ns, ss, dof = [], [], 0.0, 0
    for vals in per_dataset.values():
        v = np.asarray(vals, float)
        means.append(v.mean()); ns.append(len(v))
        ss += float(((v - v.mean()) ** 2).sum()); dof += len(v) - 1
    means, ns = np.asarray(means), np.asarray(ns, float)
    sigma2 = ss / dof if dof > 0 else 0.05
    sigma2 = max(sigma2, 1e-4)
    w = ns / sigma2
    mu_w = float((w * means).sum() / w.sum())
    if len(means) < 2:
        return mu_w, 0.25, sigma2
    Q = float((w * (means - mu_w) ** 2).sum())
    denom = w.sum() - (w ** 2).sum() / w.sum()
    tau2 = max(0.0, (Q - (len(means) - 1)) / denom) if denom > 0 else 0.0
    return mu_w, tau2, sigma2


def beta_from_hier(mu: float, tau2: float, nu_max: float = 20.0) -> tuple[float, float]:
    """Beta o sredniej mu i wariancji tau2 — sila prioru wynika z tau2, nie z reki."""
    mu = float(np.clip(mu, 0.02, 0.98))
    var = max(tau2, 1e-4)
    nu = mu * (1 - mu) / var - 1.0
    nu = float(np.clip(nu, 2.0, nu_max))
    return mu * nu, (1 - mu) * nu


# --- polityki -----------------------------------------------------------------------------

WINDOW = 5      # okno ekstremalne Fialho: kredyt = najlepsza poprawa z W ostatnich


def run_policy(kind, prior, pools, acts, T, rng, credit="signed", eta=0.0):
    """Jedna symulacja. Zwraca (suma r+, max r) - ocena zawsze w skali wyniku, nie kredytu.

    kind:   "ts" | "coverage" (po jednym pociagnieciu kazdej akcji na starcie) | "uniform"
    credit: czego uczy sie sterownik
              "signed" - z = (r+1)/2, posterior estymuje (1+E[r])/2      (stan przed zmiana)
              "unit"   - z = max(r,0), posterior estymuje E[r+]          (paired_ei, P1)
              "window" - z = max z W ostatnich r+ tej akcji              (Fialho, PPSN 2008)
    eta:    podloga eksploracji - z prawdopodobienstwem eta wybor jednostajny zamiast TS.
            Daje P(u_t = k* | H_t) >= eta/K w KAZDEJ chwili, czego dowod zbieznosci
            wymaga, a czego czysty TS nie spelnia (jego celem jest P -> 0 dla slabych
            ramion). Zarzut Michala do zalozenia 3 ze slajdow.
    """
    a_ = np.array([prior.get(a, (1.0, 1.0))[0] for a in acts], float)
    b_ = np.array([prior.get(a, (1.0, 1.0))[1] for a in acts], float)
    untried = list(range(len(acts)))
    rng.shuffle(untried)
    okna = [[] for _ in acts]
    total, best = 0.0, -np.inf
    for _t in range(T):
        if kind == "coverage" and untried:
            i = untried.pop()
        elif kind == "uniform" or (eta > 0 and rng.random() < eta):
            i = int(rng.integers(len(acts)))
        else:
            i = int(np.argmax(rng.beta(a_, b_)))
        r = float(rng.choice(pools[acts[i]]))
        total += max(r, 0.0)
        best = max(best, r)
        if credit == "unit":
            z = max(r, 0.0)
        elif credit == "window":
            okna[i].append(max(r, 0.0)); okna[i] = okna[i][-WINDOW:]
            z = max(okna[i])
        else:
            z = (r + 1) / 2
        a_[i] += z; b_[i] += 1 - z
    return total, best


# nazwa -> (kind, prior hierarchiczny?, T, credit, maska A(D), eta)
POLICIES = [
    ("BASE_cov_T10",      ("coverage", False, 10, "signed", False, 0.0)),
    ("ts_flat_T10",       ("ts",       False, 10, "signed", False, 0.0)),
    ("uniform_T10",       ("uniform",  False, 10, "signed", False, 0.0)),
    ("P1_ei_T10",         ("ts",       False, 10, "unit",   False, 0.0)),
    ("P2_mask_T10",       ("ts",       False, 10, "signed", True,  0.0)),
    ("P1P2_T10",          ("ts",       False, 10, "unit",   True,  0.0)),
    ("hier_T10",          ("ts",       True,  10, "signed", False, 0.0)),
    ("uniform_T25",       ("uniform",  False, 25, "signed", False, 0.0)),
    ("ts_flat_T25",       ("ts",       False, 25, "signed", False, 0.0)),
    ("P1_ei_T25",         ("ts",       False, 25, "unit",   False, 0.0)),
    ("P2_mask_T25",       ("ts",       False, 25, "signed", True,  0.0)),
    ("P1P2_T25",          ("ts",       False, 25, "unit",   True,  0.0)),
    ("P1P2_eta10_T25",    ("ts",       False, 25, "unit",   True,  0.10)),
    ("P1P2_eta20_T25",    ("ts",       False, 25, "unit",   True,  0.20)),
    ("P1P2_window_T25",   ("ts",       False, 25, "window", True,  0.0)),
    ("P1P2_win_eta10_T25",("ts",       False, 25, "window", True,  0.10)),
    ("hier_T25",          ("ts",       True,  25, "signed", False, 0.0)),
    ("hier_ei_T25",       ("ts",       True,  25, "unit",   False, 0.0)),
]
BASE = "BASE_cov_T10"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replays", type=int, default=6000)
    ap.add_argument("--min-actions", type=int, default=4)
    ap.add_argument("--min-obs", type=int, default=2)
    ap.add_argument("--out", default="results/hier_prior_replay.csv")
    args = ap.parse_args()

    rows = collect()
    pools = collections.defaultdict(lambda: collections.defaultdict(list))
    for ds, a, r in rows:
        pools[ds][a].append(r)
    usable = {ds: {a: v for a, v in d.items() if len(v) >= args.min_obs}
              for ds, d in pools.items()}
    usable = {ds: d for ds, d in usable.items() if len(d) >= args.min_actions}
    print(f"{len(rows)} par (zbior, akcja, nagroda); {len(pools)} zbiorow, "
          f"{len(usable)} z >={args.min_actions} akcjami po >={args.min_obs} obserwacji")

    res = collections.defaultdict(list)
    per_ds = []
    for ds, d in sorted(usable.items()):
        acts = [a for a in STRATEGIES if a in d]
        # A(D): akcja dowodliwie pusta = pula nagrod ma zerowa srednia I zerowy rozrzut.
        # Tu spelnia to encoding_method (25 pociagniec, r = 0,000 za kazdym razem).
        acts_masked = [a for a in acts
                       if not (abs(float(np.mean(d[a]))) < 1e-9 and float(np.std(d[a])) < 1e-9)]
        prior = {}
        for a in acts:
            others = {o: [(x + 1) / 2 for x in pools[o][a]] for o in pools if o != ds and a in pools[o]}
            if len(others) < 2:
                continue
            mu, tau2, _ = hier_fit(others)
            prior[a] = beta_from_hier(mu, tau2)
        rng = np.random.default_rng(abs(hash(ds)) % 2**32)
        row = {"dataset": ds, "K": len(acts), "K_masked": len(acts_masked)}
        for name, (kind, use_prior, T, credit, mask, eta) in POLICIES:
            A = acts_masked if mask else acts
            pr = prior if use_prior else {}
            sims = [run_policy(kind, pr, d, A, T, rng, credit=credit, eta=eta)
                    for _ in range(args.replays)]
            tot = float(np.mean([x[0] for x in sims])); mx = float(np.mean([x[1] for x in sims]))
            res[name].append((tot, mx))
            row[f"{name}_sum"] = round(tot, 3); row[f"{name}_max"] = round(mx, 3)
        per_ds.append(row)
        print(f"  {ds:<34} K={len(acts)} -> A(D)={len(acts_masked)}   "
              f"baza max {row[BASE + '_max']:+.3f}  P1P2_T25 {row['P1P2_T25_max']:+.3f}", flush=True)

    print(f"\n=== {len(per_ds)} zbiorow x {args.replays} symulacji; d liczone sparowanie wzgledem "
          f"{BASE} (stan przed zmianami)")
    print(f"{'polityka':<21}{'suma r+':>9}{'max r':>8}{'d suma':>9}{'d max':>8}{'wygr. max':>11}")
    base_sum = np.array([x[0] for x in res[BASE]]); base_max = np.array([x[1] for x in res[BASE]])
    ranking = []
    for name, _ in POLICIES:
        S = np.array([x[0] for x in res[name]]); M = np.array([x[1] for x in res[name]])
        ds_, dm_ = S - base_sum, M - base_max
        wins = f"{int((dm_ > 0).sum())}/{len(dm_)}"
        print(f"{name:<21}{S.mean():>9.3f}{M.mean():>8.3f}{ds_.mean():>+9.3f}{dm_.mean():>+8.3f}{wins:>11}")
        ranking.append((name, float(ds_.mean()), float(dm_.mean())))

    print("\nnajlepsze po zebranej poprawie (suma r+):")
    for n, a_, b_ in sorted(ranking, key=lambda x: -x[1])[:5]:
        print(f"  {n:<21} d suma {a_:+.3f}   d max {b_:+.3f}")
    print("najlepsze po rekordzie (max r):")
    for n, a_, b_ in sorted(ranking, key=lambda x: -x[2])[:5]:
        print(f"  {n:<21} d max {b_:+.3f}   d suma {a_:+.3f}")

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    import csv
    with open(out, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(per_ds[0]))
        wr.writeheader(); wr.writerows(per_ds)
    print(f"\nzapisane: {out}")


if __name__ == "__main__":
    main()
