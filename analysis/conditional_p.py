"""p i Delta_min oszacowane WARUNKOWO NA ZAPASIE, a nie globalnie.

Powod: zalozenie A twierdzenia 12.1 (docs/czytaj/08_teoria.md rozdz. 12) zada, zeby istnialo
JEDNOSTAJNE p > 0 spelniajace P(poprawa >= Delta_min | k*, H_t) >= p dla kazdej historii
z e_t > 0. Zmierzylismy (rozdz. 13), ze p jest niemal liniowa funkcja zapasu do sufitu
(Pearson 0,975 na poziomie zbiorow), wiec przy zapasie -> 0 mamy p -> 0 i jednostajne p
NIE ISTNIEJE. Twierdzenie musi byc zatem warunkowe:

    dla kazdego h_0 > 0 istnieje p(h_0) > 0 takie, ze na zbiorze historii z zapasem >= h_0
    zachodzi P(poprawa >= Delta_min | k*, H_t) >= p(h_0).

Ten skrypt szacuje p(h_0) dla siatki progow zapasu. Trzy decyzje metodologiczne, te same co
w analysis/tau_bound.py, bo inaczej liczby nie byly by porownywalne:

  1. p dotyczy k*, wiec bierzemy MAKSIMUM po akcjach - ale wybor maksimum po fakcie wymaga
     poprawki Bonferroniego na |A| kandydatow;
  2. p ma byc ograniczeniem DOLNYM, wiec dolna granica ufnosci Wilsona, nie estymator punktowy;
  3. granica ma byc jednostajna po historiach, wiec w obrebie pasma zapasu bierzemy gorszy
     z wynikow dla pierwszej i drugiej polowy przebiegu.

Uzycie: python -m analysis.conditional_p [--out results/conditional_p.json]
"""

import argparse
import collections
import csv
import glob
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import norm

from mlagents.control.base import STRATEGIES
from mlagents.control.thompson import ETA

DMIN_GRID = [0.002, 0.005, 0.010]
PROGI_ZAPASU = [0.00, 0.02, 0.05, 0.10]      # h_0: warunkujemy na zapas >= h_0
ALPHA = 0.05
MARGINES = 0.01


def wilson_lcb(k: float, n: int, alpha: float) -> float:
    """Dolna granica ufnosci Wilsona dla proporcji."""
    if n <= 0:
        return 0.0
    z = float(norm.ppf(1 - alpha / 2))
    ph = k / n
    c = z * z / n
    centre = (ph + c / 2) / (1 + c)
    half = z * math.sqrt(ph * (1 - ph) / n + c / (4 * n)) / (1 + c)
    return max(0.0, centre - half)


def sufity() -> dict[str, float]:
    out = {}
    try:
        for r in csv.DictReader(open("results/screen_cc18_v1.csv", encoding="utf-8")):
            for kol in ("tabpfn", "probe_best"):
                try:
                    v = float(r.get(kol, ""))
                except (TypeError, ValueError):
                    continue
                if v == v:
                    out[r["dataset"]] = v
                    break
    except OSError:
        pass
    return out


def obserwacje():
    """(zbior, akcja, zapas przed iteracja, poprawa rekordu, faza przebiegu)."""
    rows = []
    for run in sorted(glob.glob("results/controller_study/2026*")):
        for sol in Path(run).glob("solutions/*/*/"):
            log = sol / "strategy_log.jsonl"
            req = {}
            if log.exists():
                for line in open(log, encoding="utf-8"):
                    e = json.loads(line)
                    if e.get("selected_strategy"):
                        req[e["iteration"] + 1] = e["selected_strategy"]
            mets = {}
            for mf in sol.glob("metrics_iteration_*.json"):
                m = json.load(open(mf, encoding="utf-8"))
                a = (m.get("metrics") or {}).get("accuracy")
                if m.get("status") == "success" and a is not None:
                    mets[int(mf.stem.rsplit("_", 1)[-1])] = float(a)
            if len(mets) < 2:
                continue
            srodek = (max(mets) + min(mets)) / 2
            rekord = None
            for it in sorted(mets):
                if rekord is not None and req.get(it):
                    rows.append((sol.name, req[it], rekord, max(0.0, mets[it] - rekord),
                                 "I" if it <= srodek else "II"))
                rekord = mets[it] if rekord is None else max(rekord, mets[it])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/conditional_p.json")
    args = ap.parse_args()

    suf = sufity()
    obs = obserwacje()
    najlepszy = {}
    for ds, _, rek, popr, _ in obs:
        najlepszy[ds] = max(najlepszy.get(ds, 0.0), rek + popr)
    dane = []
    for ds, akcja, rek, popr, faza in obs:
        y_max = max(suf.get(ds, 0.0), najlepszy.get(ds, 0.0) + MARGINES)
        dane.append((ds, akcja, y_max - rek, popr, faza))
    print(f"{len(dane)} iteracji z akcja i policzalnym zapasem, "
          f"{len({d[0] for d in dane})} zbiorow, |A| = {len(STRATEGIES)}")

    K = len(STRATEGIES)
    wynik = {"eta": ETA, "K": K, "n": len(dane), "pasma": []}
    print(f"\n{'zapas >=':>10}{'Delta_min':>11}{'n':>7}{'akcja':>22}{'n_akcji':>9}"
          f"{'p^':>8}{'p LCB':>8}{'q = eta*p/K':>13}")
    for h0 in PROGI_ZAPASU:
        pasmo = [d for d in dane if d[2] >= h0]
        if len(pasmo) < 30:
            continue
        for dmin in DMIN_GRID:
            # p dla k*: maksimum po akcjach, liczone osobno w kazdej polowie przebiegu,
            # a nastepnie brana polowa GORSZA - granica ma byc jednostajna po historiach
            kandydaci = {}
            for faza in ("I", "II"):
                per = collections.defaultdict(list)
                for _, akcja, _, popr, f in pasmo:
                    if f == faza:
                        per[akcja].append(1.0 if popr >= dmin else 0.0)
                per = {a: v for a, v in per.items() if len(v) >= 5}
                if not per:
                    continue
                best = max(per, key=lambda a: float(np.mean(per[a])))
                kandydaci[faza] = (best, float(np.mean(per[best])), len(per[best]))
            if len(kandydaci) < 2:
                continue
            akcja, p_hat, n_a = min(kandydaci.values(), key=lambda x: x[1])
            p_lcb = wilson_lcb(p_hat * n_a, n_a, ALPHA / K)
            q = ETA * p_lcb / K
            print(f"{h0:>10.2f}{dmin:>11.3f}{len(pasmo):>7}{akcja:>22}{n_a:>9}"
                  f"{p_hat:>8.3f}{p_lcb:>8.3f}{q:>13.5f}")
            wynik["pasma"].append({"h0": h0, "dmin": dmin, "n_pasmo": len(pasmo),
                                   "akcja": akcja, "n_akcji": n_a, "p_hat": round(p_hat, 4),
                                   "p_lcb": round(p_lcb, 4), "q": round(q, 6)})

    print("\n=== Odczyt twierdzenia warunkowego")
    print("Dla kazdego progu zapasu h_0 powyzsza tabela daje p(h_0), a stad")
    print("  E[tau] <= ceil(e_0/Delta_min) * K / (eta * p(h_0))   na historiach z zapasem >= h_0.")
    naj = [w for w in wynik["pasma"] if w["dmin"] == 0.005]
    if len(naj) >= 2:
        r = max(naj, key=lambda w: w["h0"])["p_lcb"] / max(1e-9, min(naj, key=lambda w: w["h0"])["p_lcb"])
        print(f"\np(h_0) rosnie z progiem zapasu {r:.1f}-krotnie miedzy skrajnymi pasmami")
        print("(przy Delta_min = 0,005). To jest liczbowa postac warunkowosci zalozenia A.")

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(wynik, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nzapisane: {out}")


if __name__ == "__main__":
    main()
