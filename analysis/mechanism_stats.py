"""Wszystkie liczby mechanizmu z docs/czytaj/08_teoria.md §9-§13, jedna komenda, jedno zrodlo.

Powod istnienia: czesc liczb cytowanych w teoria.md i notatce byla policzona jednorazowymi
komendami w powloce. Nieodtwarzalna liczba w pracy doktorskiej jest bezuzyteczna, nawet gdy
prawdziwa. Ten skrypt liczy je wszystkie z tych samych dziennikow i zapisuje do JSON.

Sekcje odpowiadaja rozdzialom teoria.md:
  A  wartosc akcji: E[r], E[r+], odchylenia, udzialy pociagniec, korelacje rangowe   (§9, §10)
  B  koszt fazy pokrycia: Sigma(mu* - mu_a) wobec 10*mu*                            (§9)
  C  monotonicznosc lidera: spadki rekordu i odbicie po zlej iteracji               (§10)
  D  cenzura budzetu: iteracja ostatniej poprawy, krotkie vs dlugie przebiegi       (§9)
  E  niestacjonarnosc: E[r+] w pierwszej i drugiej polowie przebiegu                (§12)
  F  podloga eksploracji: P(slabego ramienia) z podloga i bez                       (§12)

Uzycie: python -m analysis.mechanism_stats [--out results/mechanism_stats.json]
"""

import argparse
import collections
import glob
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from mlagents.control.base import STRATEGIES
from mlagents.control.reward import paired_reward
from mlagents.control.thompson import ETA


def load():
    """Przebiegi z dysku: accuracy i strategia per iteracja, tylko udane iteracje."""
    runs = []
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
                mm = m.get("metrics") or {}
                if m.get("status") == "success" and mm.get("accuracy") is not None:
                    mets[int(mf.stem.rsplit("_", 1)[-1])] = {
                        "accuracy": float(mm["accuracy"]),
                        "folds": [f["accuracy"] for f in (mm.get("folds") or [])]}
            if mets:
                runs.append({"dataset": sol.name, "arm": sol.parent.name,
                             "mets": mets, "req": req})
    return runs


def rewards(runs):
    """(zbior, akcja, nagroda sparowana wobec lidera, faza) - jak w §10."""
    out = []
    for r in runs:
        mets = {k: v for k, v in r["mets"].items() if len(v["folds"]) == 10}
        if not mets:
            continue
        srodek = (max(mets) + min(mets)) / 2
        for it, a in r["req"].items():
            if it not in mets:
                continue
            prev = [k for k in mets if k < it]
            if not prev:
                continue
            best = max(prev, key=lambda k: mets[k]["accuracy"])
            rw, _ = paired_reward(mets[it]["accuracy"], mets[best]["accuracy"],
                                  mets[best]["accuracy"],
                                  current_folds=mets[it]["folds"],
                                  best_folds=mets[best]["folds"])
            out.append((r["dataset"], a, rw, "I" if it <= srodek else "II"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/mechanism_stats.json")
    args = ap.parse_args()
    runs = load()
    rw = rewards(runs)
    wynik = {"n_przebiegow": len(runs), "n_nagrod": len(rw),
             "n_zbiorow": len({r["dataset"] for r in runs})}
    print(f"{len(runs)} przebiegow, {len(rw)} nagrod, {wynik['n_zbiorow']} zbiorow")

    # --- A. wartosc akcji ---------------------------------------------------------------
    per = collections.defaultdict(list)
    for _, a, x, _ in rw:
        per[a].append(x)
    tot = sum(len(v) for v in per.values())
    A = {}
    print(f"\n=== A. wartosc akcji (§9, §10)")
    print(f"{'akcja':<22}{'n':>5}{'udzial':>8}{'E[r]':>9}{'E[r+]':>9}{'sd r':>8}{'sd r+':>8}"
          f"{'P(r>0.6)':>10}{'E[r|r>0]':>10}")
    for a in sorted(per, key=lambda k: -float(np.mean(np.clip(per[k], 0, None)))):
        v = np.asarray(per[a]); vp = np.clip(v, 0, None); pos = v[v > 0]
        A[a] = {"n": len(v), "udzial": len(v) / tot, "E_r": float(v.mean()),
                "E_rplus": float(vp.mean()), "sd_r": float(v.std()), "sd_rplus": float(vp.std()),
                "P_r_gt_06": float((v > 0.6).mean()),
                "E_r_gdy_dodatnie": float(pos.mean()) if len(pos) else 0.0}
        print(f"{a:<22}{len(v):>5}{len(v)/tot:>8.1%}{v.mean():>9.3f}{vp.mean():>9.3f}"
              f"{v.std():>8.3f}{vp.std():>8.3f}{(v>0.6).mean():>10.2f}"
              f"{(pos.mean() if len(pos) else 0):>10.3f}")
    ks = list(A)
    wynik["akcje"] = A
    wynik["rho_srednia_vs_ogon"] = float(spearmanr([A[k]["E_r"] for k in ks],
                                                   [A[k]["P_r_gt_06"] for k in ks]).statistic)
    wynik["rho_Er_vs_Erplus"] = float(spearmanr([A[k]["E_r"] for k in ks],
                                                [A[k]["E_rplus"] for k in ks]).statistic)
    print(f"  korelacja rangowa E[r] vs P(r>0,6): {wynik['rho_srednia_vs_ogon']:.3f}")
    print(f"  korelacja rangowa E[r] vs E[r+]   : {wynik['rho_Er_vs_Erplus']:.3f}")

    # --- B. koszt fazy pokrycia --------------------------------------------------------
    mu = {a: A[a]["E_r"] for a in A}
    best = max(mu, key=mu.get)
    koszt = float(sum(mu[best] - mu[a] for a in mu if a != best))
    wynik["pokrycie"] = {"najlepsza_akcja": best, "mu_najlepszej": mu[best],
                         "suma_luk": koszt, "osiagalne_T10": 10 * mu[best]}
    print(f"\n=== B. faza pokrycia (§9): suma luk = {koszt:.3f}, "
          f"maksymalny zysk przy 10 pociagnieciach najlepszej = {10*mu[best]:.3f}")

    # --- C. monotonicznosc lidera -----------------------------------------------------
    spadki = przejscia = 0
    odbicia = []
    for r in runs:
        ks_ = sorted(r["mets"])
        rek = -np.inf
        for it in ks_:
            nowy = max(rek, r["mets"][it]["accuracy"])
            if rek > -np.inf:
                przejscia += 1
                spadki += int(nowy < rek - 1e-9)
            rek = nowy
        for i in range(1, len(ks_) - 1):
            prev_best = max(r["mets"][k]["accuracy"] for k in ks_[:i])
            if r["mets"][ks_[i]]["accuracy"] < prev_best - 0.01:
                odbicia.append(r["mets"][ks_[i+1]]["accuracy"] - r["mets"][ks_[i]]["accuracy"])
    wynik["monotonicznosc"] = {"przejscia": przejscia, "spadki_rekordu": spadki,
                               "n_po_zlej_iteracji": len(odbicia),
                               "odbicie_srednie": float(np.mean(odbicia)) if odbicia else None,
                               "odbicie_mediana": float(np.median(odbicia)) if odbicia else None,
                               "udzial_w_gore": float(np.mean(np.array(odbicia) > 0)) if odbicia else None}
    print(f"\n=== C. monotonicznosc lidera (§10): {spadki} spadkow rekordu na {przejscia} przejsciach; "
          f"po zlej iteracji nastepna lepsza o {np.mean(odbicia):+.4f} "
          f"(mediana {np.median(odbicia):+.4f}, w gore w {np.mean(np.array(odbicia)>0):.0%})")

    # --- D. cenzura budzetu ------------------------------------------------------------
    grupy = {"krotkie": [], "dlugie": []}
    for r in runs:
        if len(r["mets"]) < 8:
            continue
        T = max(r["mets"])
        rek, itb = -1.0, 0
        for it in sorted(r["mets"]):
            if r["mets"][it]["accuracy"] > rek:
                rek, itb = r["mets"][it]["accuracy"], it
        do10 = max(v["accuracy"] for k, v in r["mets"].items() if k <= 10)
        grupy["dlugie" if T >= 15 else "krotkie"].append((T, itb, rek, rek - do10))
    D = {}
    for g, v in grupy.items():
        if not v:
            continue
        itb = np.array([x[1] for x in v]); strata = np.array([x[3] for x in v])
        D[g] = {"n": len(v), "mediana_dlugosci": float(np.median([x[0] for x in v])),
                "mediana_iteracji_rekordu": float(np.median(itb)),
                "udzial_rekordow_po_10": float(np.mean(itb >= 11)),
                "strata_z_uciecia_srednia": float(strata.mean()),
                "strata_z_uciecia_mediana": float(np.median(strata)),
                "strata_max": float(strata.max())}
        print(f"\n=== D. cenzura budzetu (§9), {g}: n={len(v)}, mediana dlugosci "
              f"{np.median([x[0] for x in v]):.0f}, rekord w iteracji (mediana) {np.median(itb):.0f}, "
              f"po 10. w {np.mean(itb>=11):.0%}, strata z uciecia na 10: srednia {strata.mean():+.4f}")
    wynik["cenzura"] = D

    # --- E. niestacjonarnosc -----------------------------------------------------------
    pol = collections.defaultdict(lambda: {"I": [], "II": []})
    for _, a, x, f in rw:
        pol[a][f].append(max(x, 0.0))
    E = {}
    print(f"\n=== E. niestacjonarnosc (§12): E[r+] w polowach przebiegu")
    for a in sorted(pol):
        I, II = pol[a]["I"], pol[a]["II"]
        if len(I) < 5 or len(II) < 5:
            continue
        E[a] = {"E_rplus_I": float(np.mean(I)), "E_rplus_II": float(np.mean(II)),
                "n_I": len(I), "n_II": len(II)}
        print(f"  {a:<22}{np.mean(I):>8.3f} -> {np.mean(II):>6.3f}   "
              f"({np.mean(II)-np.mean(I):+.3f}, n={len(I)}/{len(II)})")
    if E:
        rI = [E[a]["E_rplus_I"] for a in E]; rII = [E[a]["E_rplus_II"] for a in E]
        wynik["niestacjonarnosc"] = {"akcje": E,
            "rho_uporzadkowania_miedzy_polowami": float(spearmanr(rI, rII).statistic),
            "udzial_akcji_ze_spadkiem": float(np.mean([E[a]["E_rplus_II"] < E[a]["E_rplus_I"] for a in E]))}
        print(f"  korelacja rangowa uporzadkowania miedzy polowami: "
              f"{wynik['niestacjonarnosc']['rho_uporzadkowania_miedzy_polowami']:.3f}; "
              f"spadek u {wynik['niestacjonarnosc']['udzial_akcji_ze_spadkiem']:.0%} akcji")

    # --- F. podloga eksploracji --------------------------------------------------------
    from mlagents.control import get_controller
    F = {}
    for eta, nazwa in ((ETA, "z_podloga"), (0.0, "bez_podlogi")):
        c = get_controller("thompson", seed=3, reward_scale="unit", eta=eta)
        for _ in range(200):
            c.update("feature_selection", 0.0)      # ramie, ktore nigdy nie poprawia
            c.update("ensemble", 0.6)
        lic = collections.Counter(c.select() for _ in range(20000))
        F[nazwa] = {"eta": eta, "P_slabego_ramienia": lic["feature_selection"] / 20000}
    F["podloga_teoretyczna"] = ETA / len(STRATEGIES)
    wynik["podloga"] = F
    print(f"\n=== F. podloga eksploracji (§12): P(slabego ramienia) po 200 aktualizacjach")
    print(f"  z podloga eta={ETA}: {F['z_podloga']['P_slabego_ramienia']:.4f}   "
          f"bez podlogi: {F['bez_podlogi']['P_slabego_ramienia']:.4f}   "
          f"teoretyczna eta/K = {F['podloga_teoretyczna']:.4f}")

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(wynik, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nzapisane: {out}")


if __name__ == "__main__":
    main()
