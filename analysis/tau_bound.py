"""Oszacowanie Delta_min i p z dziennikow, granica na E[tau] i jej sprawdzenie na przebiegach.

Twierdzenie (docs/czytaj/08_teoria.md §12, postac po recenzji slajdow 25-28): przy podlodze eksploracji
eta i zalozeniu, ze dla kazdej historii z e_t > 0 zachodzi
    P(y_{t+1} >= y_t + dmin | u_t = k*, H_t) >= p,
kazdy krok konczy sie sukcesem z prawdopodobienstwem co najmniej q = eta * p / |A(D)|, wiec
    E[tau] <= ceil(Delta / dmin) / q,     P(tau > T) <= P(Bin(T, q) < ceil(Delta / dmin)),
gdzie tau to liczba iteracji do podniesienia rekordu o Delta_cel.

Ten skrypt zamienia te forme w LICZBE i sprawdza ja na danych:

1. dmin: siatka progow przyrostu rekordu (w jednostkach accuracy).
2. p: dla kazdej akcji P(przyrost rekordu >= dmin | ta akcja); jako p dla k* bierzemy maksimum
   po akcjach. Poniewaz wartosc akcji maleje z poziomem rekordu (zmierzone: §12), dla granicy
   JEDNOSTAJNEJ bierzemy p_min = min(pierwsza polowa, druga polowa) - inaczej granica
   opieralaby sie na p zawyzonym przez wczesne iteracje.
3. q_floor = eta * p_min / |A(D)| - gwarancja z samej podlogi, bez zaslugi dla Thompsona.
   q_real  = zmierzony udzial iteracji z przyrostem >= dmin pod RZECZYWISTA polityka.
   Iloraz q_real / q_floor to liczbowa postac podzialu odpowiedzialnosci z recenzji:
   podloga odpowiada za zbieznosc, Thompson za efektywnosc.
4. tau zaobserwowane: pierwsza iteracja, w ktorej rekord przekroczyl wynik startowy o Delta_cel.
   Przebiegi, ktore nie osiagnely Delta_cel, sa cenzurowane - podajemy ich udzial, bo bez tego
   srednia z osiagnietych jest obciazona w dol.
5. Podzial po zapasie w zbiorze (luka sonda->TabPFN z results/screen_cc18_v1.csv), bo p zanika
   przy sufitie - to ta sama zaleznosc, ktora czyni rownanie (5) ze slajdu 28 falszywym.

Uzycie: python -m analysis.tau_bound [--eta 0.10] [--out results/tau_bound.csv]
"""

import argparse
import csv
import glob
import json
import math
from pathlib import Path

import numpy as np

from mlagents.control.thompson import ETA

DMIN_GRID = [0.002, 0.005, 0.010, 0.020]
GAIN_GRID = [0.01, 0.02, 0.03]
K_ACTIONS = 9          # |A| z mlagents.control.base.STRATEGIES; A(D) bywa mniejsze
ALPHA = 0.05


def wilson_lcb(k: float, n: int, alpha: float) -> float:
    """Dolna granica ufnosci Wilsona dla proporcji. p w twierdzeniu ma byc ograniczeniem
    DOLNYM, wiec estymator punktowy nie wystarcza. Dodatkowo p = max po akcjach jest
    wybierane po fakcie z |A| kandydatow, wiec poziom dzielimy Bonferronim - to ten sam
    winner's curse, ktory zarzucamy slajdom (docs/czytaj/08_teoria.md §1)."""
    from scipy.stats import norm
    if n <= 0:
        return 0.0
    z = float(norm.ppf(1 - alpha / 2))
    ph = k / n
    c = z * z / n
    centre = (ph + c / 2) / (1 + c)
    half = z * math.sqrt(ph * (1 - ph) / n + c / (4 * n)) / (1 + c)
    return max(0.0, centre - half)


def trajectories():
    """Przebieg -> lista (iteracja, accuracy, strategia, rekord_przed). Tylko udane iteracje."""
    out = []
    for run in sorted(glob.glob("results/controller_study/2026*")):
        for sol in Path(run).glob("solutions/*/*/"):
            log = sol / "strategy_log.jsonl"
            requested = {}
            if log.exists():
                for line in open(log, encoding="utf-8"):
                    e = json.loads(line)
                    if e.get("selected_strategy"):
                        requested[e["iteration"] + 1] = e["selected_strategy"]
            mets = {}
            for mf in sol.glob("metrics_iteration_*.json"):
                m = json.load(open(mf, encoding="utf-8"))
                if m.get("status") == "success" and (m.get("metrics") or {}).get("accuracy") is not None:
                    mets[int(mf.stem.rsplit("_", 1)[-1])] = float(m["metrics"]["accuracy"])
            if len(mets) < 3:
                continue
            kroki, rekord = [], None
            for it in sorted(mets):
                kroki.append({"iteration": it, "accuracy": mets[it],
                              "strategy": requested.get(it), "best_before": rekord})
                rekord = mets[it] if rekord is None else max(rekord, mets[it])
            out.append({"dataset": sol.name, "arm": sol.parent.name, "path": str(sol),
                        "steps": kroki, "T": len(kroki),
                        "n_actions": len({k["strategy"] for k in kroki if k["strategy"]})})
    return out


def gains(runs):
    """(strategia, przyrost rekordu, faza) dla kazdej iteracji z policzalnym rekordem przed."""
    out = []
    for r in runs:
        polowa = r["T"] / 2
        for i, k in enumerate(r["steps"]):
            if k["best_before"] is None or not k["strategy"]:
                continue
            out.append((k["strategy"], max(0.0, k["accuracy"] - k["best_before"]),
                        "I" if i <= polowa else "II", r["dataset"]))
    return out


def success_prob(g, dmin, faza=None, dataset=None):
    """P(przyrost >= dmin) per akcja oraz pod rzeczywista polityka."""
    sel = [(a, d) for a, d, f, ds in g
           if (faza is None or f == faza) and (dataset is None or ds == dataset)]
    per = {}
    for a, d in sel:
        per.setdefault(a, []).append(1.0 if d >= dmin else 0.0)
    per = {a: (float(np.mean(v)), len(v)) for a, v in per.items() if len(v) >= 5}
    realized = float(np.mean([1.0 if d >= dmin else 0.0 for _, d in sel])) if sel else float("nan")
    return per, realized, len(sel)


def observed_tau(runs, target_gain):
    """Liczba iteracji do podniesienia rekordu o target_gain wzgledem wyniku startowego."""
    osiagnete, cenzura = [], 0
    for r in runs:
        y0 = r["steps"][0]["accuracy"]
        rekord, tau = y0, None
        for i, k in enumerate(r["steps"][1:], start=1):
            rekord = max(rekord, k["accuracy"])
            if rekord >= y0 + target_gain:
                tau = i
                break
        (osiagnete.append(tau) if tau is not None else None)
        if tau is None:
            cenzura += 1
    return osiagnete, cenzura


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eta", type=float, default=ETA)
    ap.add_argument("--K", type=float, default=K_ACTIONS,
                    help="|A(D)| w granicy. Domyslnie 9 (pelna pula). UWAGA: liczba akcji "
                         "UZYTYCH w dzienniku jest mniejsza i wstawienie jej zawyzaloby q")
    ap.add_argument("--out", default="results/tau_bound.csv")
    args = ap.parse_args()

    runs = trajectories()
    g = gains(runs)
    K = float(args.K)
    uzyte = float(np.median([r["n_actions"] for r in runs if r["n_actions"]]))
    print(f"{len(runs)} przebiegow, {len(g)} iteracji z policzalnym przyrostem rekordu; "
          f"|A(D)| w granicy = {K:.0f} (akcji faktycznie uzytych w przebiegu: mediana "
          f"{uzyte:.0f}); eta = {args.eta}")

    luka = {}
    try:
        for x in csv.DictReader(open("results/screen_cc18_v1.csv", encoding="utf-8")):
            try:
                luka[x["dataset"]] = float(x["gap"])
            except (ValueError, TypeError):
                pass
    except FileNotFoundError:
        pass

    print(f"\n=== 1. p(Delta_min) dla najlepszej akcji, z rozbiciem na polowe przebiegu")
    print(f"{'D_min':>7}{'p I pol.':>10}{'p II pol.':>11}{'p^':>8}{'p LCB':>8}"
          f"{'akcja':>20}{'n':>5}{'q_floor':>9}{'q_real':>9}{'iloraz':>10}")
    wiersze = []
    for dmin in DMIN_GRID:
        pI, _, _ = success_prob(g, dmin, faza="I")
        pII, _, _ = success_prob(g, dmin, faza="II")
        wspolne = set(pI) & set(pII)
        if not wspolne:
            continue
        # p dla k*: najlepsza akcja. Dla granicy jednostajnej bierzemy jej gorsza polowe.
        aI = max(pI, key=lambda a: pI[a][0]); aII = max(pII, key=lambda a: pII[a][0])
        p_best_I, p_best_II = pI[aI][0], pII[aII][0]
        # gorsza polowa decyduje (granica ma byc jednostajna po historiach), a w niej
        # bierzemy dolna granice ufnosci, bo p w twierdzeniu jest ograniczeniem dolnym
        gorsza = (aII, pII[aII]) if p_best_II < p_best_I else (aI, pI[aI])
        a_min, (p_hat, n_a) = gorsza
        p_lcb = wilson_lcb(p_hat * n_a, n_a, ALPHA / K)
        q_floor = args.eta * p_lcb / K
        _, q_real, n = success_prob(g, dmin)
        print(f"{dmin:>7.3f}{p_best_I:>10.3f}{p_best_II:>11.3f}{p_hat:>8.3f}{p_lcb:>8.3f}"
              f"{a_min:>20}{n_a:>5}{q_floor:>9.4f}{q_real:>9.4f}{q_real / max(q_floor,1e-9):>9.1f}x")
        wiersze.append({"dmin": dmin, "p_I": round(p_best_I, 4), "p_II": round(p_best_II, 4),
                        "p_hat_min": round(p_hat, 4), "p_lcb": round(p_lcb, 4), "n_akcji": n_a,
                        "q_floor": round(q_floor, 5), "q_real": round(q_real, 4), "n_iter": n})

    print(f"\n=== 2. granica wobec danych. Wlasciwy test to P(tau > T), bo 32-55% przebiegow")
    print(f"    nie osiaga Delta_cel, wiec srednia z osiagnietych jest obciazona w dol.")
    print(f"{'D_cel':>7}{'D_min':>7}{'m':>4}{'E[t] podl.':>12}{'E[t] real.':>12}"
          f"{'tau obs.':>10}{'P(t>T) podl.':>14}{'P(t>T) real.':>14}{'nieosiag.':>11}")
    tab = []
    for target_gain in GAIN_GRID:
        obs, cenz = observed_tau(runs, target_gain)
        for w in wiersze:
            m = math.ceil(target_gain / w["dmin"])
            e_floor = m / w["q_floor"] if w["q_floor"] > 0 else float("inf")
            e_real = m / w["q_real"] if w["q_real"] > 0 else float("inf")
            from scipy.stats import binom
            # kazdy przebieg ma swoj horyzont T_i; granica: P(tau > T_i) <= P(Bin(T_i,q) < m)
            Ts = [r["T"] for r in runs]
            pf = float(np.mean([binom.cdf(m - 1, T, w["q_floor"]) for T in Ts]))
            pr = float(np.mean([binom.cdf(m - 1, T, w["q_real"]) for T in Ts]))
            print(f"{target_gain:>7.2f}{w['dmin']:>7.3f}{m:>4}{e_floor:>12.1f}{e_real:>12.1f}"
                  f"{(np.mean(obs) if obs else float('nan')):>10.1f}"
                  f"{pf:>13.0%}{pr:>14.0%}{cenz / len(runs):>11.0%}")
            tab.append({"target_gain": target_gain, "dmin": w["dmin"], "m": m,
                        "E_tau_floor": round(e_floor, 1), "E_tau_real": round(e_real, 1),
                        "tau_obs_mean": round(float(np.mean(obs)), 2) if obs else None,
                        "P_tau_gt_T_floor": round(pf, 3), "P_tau_gt_T_real": round(pr, 3),
                        "nieosiagnieto": round(cenz / len(runs), 3), "n_runs": len(runs)})

    print(f"\n=== 3. p(Delta_min = 0,005) wedlug zapasu w zbiorze (luka sonda->TabPFN)")
    print(f"{'zbior':<26}{'luka':>8}{'p najlepszej':>14}{'q_real':>9}{'przebiegow':>12}")
    for ds in sorted({r['dataset'] for r in runs}):
        n_run = sum(1 for r in runs if r["dataset"] == ds)
        per, q_real, n = success_prob(g, 0.005, dataset=ds)
        if not per:
            continue
        best = max(per, key=lambda a: per[a][0])
        lk = luka.get(ds)
        print(f"{ds:<26}{(f'{lk:.3f}' if lk == lk and lk is not None else '   —'):>8}"
              f"{per[best][0]:>14.3f}{q_real:>9.3f}{n_run:>12}")

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(tab[0])); wr.writeheader(); wr.writerows(tab)
    print(f"\nzapisane: {out}")


if __name__ == "__main__":
    main()
