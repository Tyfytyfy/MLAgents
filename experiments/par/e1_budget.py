"""Budżet niepewności E1 (ii) i moc warunku trafności (Recenzja-1, M3; analiza opisowa po recenzji, §13 13.12.2026).

Wielkość: Δ = p_kor(ENF) − p_kor(kontrola), p_kor = PPV·p̂ + (1 − NPV)·(1 − p̂), jak w e1_validity.py (ocena główna:
agent na 200 rundach E). Bootstrap w e1_validity.py losuje naraz przebiegi (w ramieniu) i rundy V1 (w warstwach);
tutaj rozkładamy wariancję Δ na składowe:

  * bootstrap częściowy: losujemy tylko jedną składową (przebiegi obu ramion albo jedną warstwę V1), resztę
    trzymamy na wartościach z próby; udział = wariancja składowej / suma wariancji składowych;
  * prawo propagacji niepewności (GUM, pierwszy rząd) jako kontrola: c_i = ∂Δ/∂x_i, u(PPV) = √(PPV(1−PPV)/n),
    u(p̂) = SD przebiegów / √n_par (ramiona niezależnie, tak jak w bootstrapie).

Moc warunku (ii) dla prawdziwej różnicy δ (domyślnie 6 pp): P(Δ̂ − z₀.₉₅·u > 0) ≈ Φ(δ/u − z₀.₉₅), gdzie składowa V1
skaluje się jak 50/n_warstwa, a składowa przebiegów jak 54/n_par (przybliżenie normalne, wariancje z bootstrapu).

    python -m experiments.par.e1_budget --rounds results/par/analysis/E/rounds.jsonl --v1 par_automation/V1 \
        --check results/par/analysis/E1_ii.json --out results/par/analysis/E1_budget.json
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import norm

Z95 = norm.ppf(0.95)


def clean(r: dict):
    """Jak w e1_validity.py: brak „czysto” przy „wykonana = nie” to „nie”; „?” przy „wykonana = ?” wyłącza rundę."""
    c = r.get("czysto")
    if c in ("tak", "nie"):
        return c == "tak"
    return False if r.get("wykonana") == "nie" else None


def load(rounds: Path, v1: Path):
    key = {k["id"]: k for k in json.loads((v1 / "V1_klucz.json").read_text(encoding="utf-8"))}
    ag = {}
    for line in (v1 / "V1_oceny_agent.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            x = json.loads(line)
            ag[x["id"]] = x
    E = [i for i in key if key[i]["zrodlo"] == "E"]
    rd = defaultdict(list)
    for line in rounds.read_text(encoding="utf-8").splitlines():
        x = json.loads(line)
        if x["D"] is not None:
            rd[(x["tag"], (x["coder"], x["dataset"], x["draw"]))].append(x["clean_narrow"])
    pairs = sorted({k for t, k in rd if t == "on"} & {k for t, k in rd if t == "off"})
    runs = {t: np.array([np.mean(rd[(t, k)]) for k in pairs]) for t in ("on", "off")}
    strata = {}
    for t in ("on", "off"):
        for s in (True, False):
            v = [clean(ag[i]) for i in E if key[i]["ramie"] == t and key[i]["warstwa_czysto"] == s and i in ag]
            strata[(t, s)] = np.array([x for x in v if x is not None], float)
    return runs, strata


def delta(runs: dict, strata: dict) -> float:
    pk = {}
    for t in ("on", "off"):
        ppv, npv, p = strata[(t, True)].mean(), 1 - strata[(t, False)].mean(), runs[t].mean()
        pk[t] = ppv * p + (1 - npv) * (1 - p)
    return pk["on"] - pk["off"]


def boot(runs, strata, B, seed, which) -> np.ndarray:
    """which: 'all' (jak e1_validity.py), 'runs' albo klucz warstwy (ramię, warstwa)."""
    rng = np.random.default_rng(seed)
    out = np.empty(B)
    for b in range(B):
        if which in ("all", "runs"):
            pp = {t: runs[t][rng.integers(0, len(runs[t]), len(runs[t]))] for t in runs}
        else:
            pp = runs
        if which == "all":
            sb = {k: v[rng.integers(0, len(v), len(v))] for k, v in strata.items()}
        elif which == "runs":
            sb = strata
        else:
            sb = dict(strata)
            v = strata[which]
            sb[which] = v[rng.integers(0, len(v), len(v))]
        out[b] = delta(pp, sb)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=Path, required=True)
    ap.add_argument("--v1", type=Path, required=True)
    ap.add_argument("--check", type=Path, help="E1_ii.json: pełny bootstrap musi odtworzyć dolną granicę")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--B", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--delta", type=float, default=0.06)
    a = ap.parse_args()

    runs, strata = load(a.rounds, a.v1)
    d = delta(runs, strata)
    full = boot(runs, strata, a.B, a.seed, "all")
    lower = float(np.quantile(full, 0.05))
    if a.check:
        ref = json.loads(a.check.read_text(encoding="utf-8"))["E1_ii_glowna_agent_E"]
        assert abs(ref["roznica_p_kor"] - d) < 1e-12, (ref["roznica_p_kor"], d)
        assert abs(ref["dolna_granica_1s_95"] - lower) < 1e-12, (ref["dolna_granica_1s_95"], lower)

    names = {"runs": "przebiegi (p̂, oba ramiona)", ("on", True): "PPV, ENF", ("on", False): "NPV, ENF",
             ("off", True): "PPV, kontrola", ("off", False): "NPV, kontrola"}
    comp = {}
    for i, w in enumerate(names):
        bs = boot(runs, strata, a.B, a.seed + 1 + i, w)
        comp[w] = float(bs.var(ddof=1))
    tot_parts = sum(comp.values())

    # GUM, pierwszy rząd
    p = {t: runs[t].mean() for t in runs}
    ppv = {t: strata[(t, True)].mean() for t in runs}
    npv = {t: 1 - strata[(t, False)].mean() for t in runs}
    sign = {"on": 1.0, "off": -1.0}
    lpu = {}
    for t in ("on", "off"):
        n_c, n_n = len(strata[(t, True)]), len(strata[(t, False)])
        lpu[(t, True)] = {"x": ppv[t], "u": float(np.sqrt(ppv[t] * (1 - ppv[t]) / n_c)), "c": sign[t] * p[t], "n": n_c}
        lpu[(t, False)] = {"x": npv[t], "u": float(np.sqrt(npv[t] * (1 - npv[t]) / n_n)), "c": -sign[t] * (1 - p[t]),
                           "n": n_n}
    lpu["runs"] = {"u2": float(sum((ppv[t] + npv[t] - 1) ** 2 * runs[t].var(ddof=1) / len(runs[t]) for t in runs)),
                   "n": len(runs["on"])}
    for k, v in lpu.items():
        if k != "runs":
            v["u2"] = (v["c"] * v["u"]) ** 2
    lpu_tot = sum(v["u2"] for v in lpu.values())

    # moc warunku (ii) dla prawdziwej różnicy a.delta: wariancja V1 ~ 50/n, przebiegów ~ n_par0/n_par
    v_runs = comp["runs"]
    v_v1 = sum(v for k, v in comp.items() if k != "runs")
    n0, npar0 = 50, len(runs["on"])

    def power(n_strat: int, n_par: int) -> float:
        u = np.sqrt(v_runs * npar0 / n_par + v_v1 * n0 / n_strat)
        return float(norm.cdf(a.delta / u - Z95))

    grid = {f"{ns}/{npar}": power(ns, npar) for ns in (50, 100, 200, 400, 1000) for npar in (54, 108)}
    # najmniejsza liczebność warstwy dla mocy 0,8 przy 54 parach (None, gdy nieosiągalna)
    need = next((ns for ns in range(50, 5001, 10) if power(ns, npar0) >= 0.8), None)
    u_runs_only = np.sqrt(v_runs)
    # najmniejsza liczba par dla mocy 0,8 przy danej liczebności warstwy V1 (None, gdy nieosiągalna)
    u80 = a.delta / (Z95 + norm.ppf(0.8))
    min_pairs = {}
    for ns in (200, 300, 400, 500, 1000, None):
        rest = u80 ** 2 - (0 if ns is None else v_v1 * n0 / ns)
        min_pairs["bez_bledu_V1" if ns is None else str(ns)] = (
            int(np.ceil(v_runs * npar0 / rest)) if rest > 0 else None)

    res = {
        "opis": __doc__.split("\n\n")[0],
        "delta_p_kor": d, "dolna_granica_1s_95": lower, "u_bootstrap_pelny": float(full.std(ddof=1)),
        "skladowe_bootstrap": [{"skladowa": names[k], "wariancja": v, "u": float(np.sqrt(v)),
                                "udzial": v / tot_parts} for k, v in comp.items()],
        "suma_wariancji_skladowych": tot_parts, "wariancja_pelna": float(full.var(ddof=1)),
        "gum_pierwszy_rzad": [{"skladowa": names[k], **{kk: float(vv) for kk, vv in v.items()},
                               "udzial": v["u2"] / lpu_tot} for k, v in lpu.items()],
        "gum_u_lacznie": float(np.sqrt(lpu_tot)),
        "moc": {"delta": a.delta, "n_warstwa/n_par": grid, "obecna": power(n0, npar0),
                "n_warstwa_dla_mocy_0.8_przy_54_parach": need,
                "moc_max_przy_54_parach_(V1_bez_bledu)": float(norm.cdf(a.delta / u_runs_only - Z95)),
                "min_par_dla_mocy_0.8_wg_n_warstwa": min_pairs},
        "B": a.B, "seed": a.seed,
    }
    text = json.dumps(res, ensure_ascii=False, indent=1)
    print(text)
    if a.out:
        a.out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
