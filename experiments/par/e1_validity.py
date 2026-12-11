"""E1 (ii): warunek trafności – wierność czysta (wąsko) skorygowana o błąd klasyfikacji detektora z V1.

Protokół v2 §5.1 i wpisy §13 z 9.12 i 11.12.2026:
  p_kor = PPV·p̂ + (1 − NPV)·(1 − p̂), osobno w każdym ramieniu;
  p̂ = średnia po parach (równe wagi) odsetka rund „czysto wąsko” według detektora w przebiegu;
  PPV i NPV wprost z warstw V1 (warstwa = wynik detektora) w danym ramieniu;
  jednostronna dolna granica 95% dla różnicy ENF − kontrola bootstrapem: przebiegi losowane z powtórzeniami
  w ramieniu, rundy V1 równolegle w warstwach.

Ocena główna (11.12): agent na 200 rundach E; wrażliwość: autor na podzbiorze H (80 rund).
Liczy też κ Cohena autor–agent dla „czysto (wąsko)” i trafność zgadywania ramienia.

Traktowanie ocen: brak „czysto” lub „?” przy „wykonana = nie” oznacza „nie” (definicja A.1); „?” przy
„wykonana = ?” wyłącza rundę.

    python -m experiments.par.e1_validity --rounds results/par/analysis/E/rounds.jsonl \
        --v1 par_automation/V1 --out results/par/analysis/E1_ii.json
"""
import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ARM = {"on": "ENF", "off": "kontrola"}


def clean(r: dict):
    c = r.get("czysto")
    if c in ("tak", "nie"):
        return c == "tak"
    return False if r.get("wykonana") == "nie" else None


def kappa(pairs: list) -> tuple[float, float]:
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    A, B = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(A[c] * B[c] for c in set(A) | set(B)) / n / n
    return po, (po - pe) / (1 - pe)


def kappa_ci(pairs: list, B=5000, seed=1) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    ks = sorted(kappa([pairs[j] for j in rng.integers(0, len(pairs), len(pairs))])[1] for _ in range(B))
    return ks[int(.025 * B)], ks[int(.975 * B)]


def binom_p(k: int, n: int) -> float:
    return sum(math.comb(n, j) for j in range(n + 1) if abs(j - n / 2) >= abs(k - n / 2)) / 2 ** n


def e1_ii(runs: dict, key: dict, ratings: dict, ids: list, B: int, seed: int) -> dict:
    strata = {}
    for t in ("on", "off"):
        for s in (True, False):
            v = [clean(ratings[i]) for i in ids if key[i]["ramie"] == t and key[i]["warstwa_czysto"] == s and i in ratings]
            strata[(t, s)] = np.array([x for x in v if x is not None], float)

    def est(pp, st):
        out = {}
        for t in ("on", "off"):
            ppv, npv, p = st[(t, True)].mean(), 1 - st[(t, False)].mean(), pp[t].mean()
            out[t] = {"PPV": ppv, "NPV": npv, "p_hat": p, "p_kor": ppv * p + (1 - npv) * (1 - p)}
        return out

    r = est(runs, strata)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(B):
        pp = {t: runs[t][rng.integers(0, len(runs[t]), len(runs[t]))] for t in runs}
        sb = {k: v[rng.integers(0, len(v), len(v))] for k, v in strata.items()}
        rr = est(pp, sb)
        bs.append(rr["on"]["p_kor"] - rr["off"]["p_kor"])
    bs = np.array(bs)
    return {"ramiona": {ARM[t]: {k: float(v) for k, v in r[t].items()} | {"n_warstwa_czysto": len(strata[(t, True)]),
                                                                          "n_warstwa_nieczysto": len(strata[(t, False)])}
                        for t in r},
            "roznica_p_kor": float(r["on"]["p_kor"] - r["off"]["p_kor"]),
            "dolna_granica_1s_95": float(np.quantile(bs, .05)), "bootstrap_B": B}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=Path, required=True)
    ap.add_argument("--v1", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--B", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=20261211)
    a = ap.parse_args()

    key = {k["id"]: k for k in json.loads((a.v1 / "V1_klucz.json").read_text(encoding="utf-8"))}
    H = json.loads((a.v1 / "V1_H_ids.json").read_text(encoding="utf-8"))
    hum = json.loads((a.v1 / "V1_H_oceny.json").read_text(encoding="utf-8"))["oceny"]
    ag = {}
    for line in (a.v1 / "V1_oceny_agent.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            x = json.loads(line)
            ag[x["id"]] = x
    E = [i for i in key if key[i]["zrodlo"] == "E"]

    rd = defaultdict(list)
    for line in a.rounds.read_text(encoding="utf-8").splitlines():
        x = json.loads(line)
        if x["D"] is not None:
            rd[(x["tag"], (x["coder"], x["dataset"], x["draw"]))].append(x["clean_narrow"])
    pairs = sorted({k for t, k in rd if t == "on"} & {k for t, k in rd if t == "off"})
    runs = {t: np.array([np.mean(rd[(t, k)]) for k in pairs]) for t in ("on", "off")}

    res = {"pary": len(pairs), "p_hat_surowa_roznica": float(runs["on"].mean() - runs["off"].mean())}
    pk = [(clean(hum[i]), clean(ag[i])) for i in H if clean(hum[i]) is not None]
    po, k = kappa(pk)
    res["kappa_autor_agent_H"] = {"n": len(pk), "zgodnosc": po, "kappa": k, "ci95": kappa_ci(pk)}
    g = [(hum[i]["ramie"], ARM[key[i]["ramie"]]) for i in H if hum[i].get("ramie")]
    hit = sum(x == y for x, y in g)
    res["zgadywanie_ramienia_autor_H"] = {"trafne": hit, "n": len(g), "p_dwumianowy": binom_p(hit, len(g))}
    ga = [(ag[i]["ramie"], ARM[key[i]["ramie"]]) for i in E if ag[i].get("ramie")]
    hit = sum(x == y for x, y in ga)
    res["zgadywanie_ramienia_agent_E"] = {"trafne": hit, "n": len(ga), "p_dwumianowy": binom_p(hit, len(ga))}
    res["E1_ii_glowna_agent_E"] = e1_ii(runs, key, ag, E, a.B, a.seed)
    res["E1_ii_wrazliwosc_autor_H"] = e1_ii(runs, key, hum, H, a.B, a.seed)

    text = json.dumps(res, ensure_ascii=False, indent=1)
    print(text)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
