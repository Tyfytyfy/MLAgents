"""Czy akcja o najwyzszym posteriorze jest akcja najbardziej poprawiajaca? (zalozenie A5)

Twierdzenie 2 (docs/czytaj/11_zbieznosc_do_sprawdzenia.md) opiera gwarancje na PODLODZE
eksploracji: q = eta/K. Ta sama granica przechodzi dla dowolnego sterownika z podloga, wiec
nie mowi nic o Thompsonie. Zeby gwarancja byla O THOMPSONIE, potrzebne jest zalozenie:

  (A5)  k*_t in argmax_a E[r_a | stan]
        akcja poprawiajaca jest akcja o najwyzszej oczekiwanej nagrodzie

Przy (A5) posterior koncentruje sie na k*, wiec P(u_t = k*) -> 1, a nie -> eta/K, i granica
E[tau] <= m/q wychodzi o dwa rzedy wielkosci lepsza. Bez (A5) Thompson moze trwale porzucic
akcje poprawiajaca i zostaje tylko podloga.

(A5) jest ZALOZENIEM EMPIRYCZNYM i tu je sprawdzamy. Operacjonalizacja:

  lewa strona  argmax posterioru = argmax (1 + suma nagrod znormalizowanych) / (2 + n_a)
               czyli dokladnie sredniej posteriora Beta, ze skurczem dla rzadkich akcji
  prawa strona argmax empirycznego P(poprawa rekordu >= Delta_min | akcja wykonana)

Dwa zastrzezenia, ktore wynik trzeba czytac razem z nimi:

  1. Uzywamy executed_strategy, nie selected_strategy - bo posterior jest aktualizowany
     wykonana akcja (mlagents/agents/improvement_agent.py). To jest ta sama lekcja co epsilon:
     przypisywanie zaslugi akcji ZAMOWIONEJ mierzy szum.
  2. Progi Delta_min = 0,005 i 0,010 leza PONIZEJ poziomu szumu (3 sigmy przy 0,025), wiec
     czesc zmierzonego P(poprawa) to maksimum z szumu. Wiersz 0,020 jest najblizszy progu.

Uzycie: python -m analysis.assumption_a5 [--out results/assumption_a5.json]
"""

import argparse
import collections
import glob
import json
from pathlib import Path

import numpy as np
from scipy import stats

from analysis.drift_form import MARGINES, sufity

PROGI = (0.005, 0.010, 0.020)
MIN_N_AKCJI = 5          # ponizej tego posterior jest praktycznie priorem


def obserwacje():
    """(zbior, reward_fn, akcja_wykonana, nagroda, zapas przed iteracja, poprawa rekordu)."""
    rows = []
    for run in sorted(glob.glob("results/controller_study/2026*")):
        for sol in Path(run).glob("solutions/*/*/"):
            log = sol / "strategy_log.jsonl"
            if not log.exists():
                continue
            # wpis z iteration=i opisuje akcje, ktora dala metrics_iteration_i (sprawdzone:
            # current_value == accuracy z tego pliku, bez przesuniecia o jeden)
            wyk = {}
            for line in open(log, encoding="utf-8"):
                e = json.loads(line)
                if e.get("executed_strategy") and e.get("reward") is not None:
                    wyk[e["iteration"]] = (e["executed_strategy"], float(e["reward"]),
                                           e.get("reward_fn", "?"))
            mets = {}
            for mf in sol.glob("metrics_iteration_*.json"):
                m = json.load(open(mf, encoding="utf-8"))
                a = (m.get("metrics") or {}).get("accuracy")
                if m.get("status") == "success" and a is not None:
                    mets[int(mf.stem.rsplit("_", 1)[-1])] = float(a)
            if len(mets) < 2:
                continue
            rekord = None
            for it in sorted(mets):
                if rekord is not None and it in wyk:
                    akcja, nagroda, rfn = wyk[it]
                    rows.append((sol.name, rfn, akcja, nagroda, rekord,
                                 max(0.0, mets[it] - rekord)))
                rekord = mets[it] if rekord is None else max(rekord, mets[it])
    return rows


def srednia_posteriora(nagrody, rfn):
    """Srednia posteriora Beta po aktualizacjach ulamkowych, jak w thompson.py.

    normalized = r dla skali 'unit' (paired_ei zwraca max(r,0) w [0,1]), inaczej (r+1)/2.
    alpha = 1 + suma(normalized), beta = 1 + suma(1 - normalized).
    """
    r = np.asarray(nagrody, dtype=float)
    norm = r if rfn == "paired_ei" else (r + 1.0) / 2.0
    norm = np.clip(norm, 0.0, 1.0)
    return float((1.0 + norm.sum()) / (2.0 + len(norm)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/assumption_a5.json")
    ap.add_argument("--zapas-max", type=float, default=None,
                    help="ogranicz do stanow blisko frontu (zapas <= wartosc)")
    args = ap.parse_args()

    suf = sufity()
    obs = obserwacje()
    najlepszy = {}
    for ds, _, _, _, rek, popr in obs:
        najlepszy[ds] = max(najlepszy.get(ds, 0.0), rek + popr)

    dane = []
    for ds, rfn, akcja, nagroda, rek, popr in obs:
        y_max = max(suf.get(ds, 0.0), najlepszy.get(ds, 0.0) + MARGINES)
        zapas = y_max - rek
        if zapas > 1e-6 and (args.zapas_max is None or zapas <= args.zapas_max):
            dane.append((ds, rfn, akcja, nagroda, zapas, popr))

    print(f"{len(obs)} iteracji z akcja wykonana i nagroda, {len(dane)} z dodatnim zapasem, "
          f"{len({d[0] for d in dane})} zbiorow")
    if args.zapas_max is not None:
        print(f"ograniczone do zapasu <= {args.zapas_max}")

    wynik = {"n_obs": len(obs), "n_uzytych": len(dane), "zapas_max": args.zapas_max,
             "progi": list(PROGI), "per_nagroda": {}}

    grupy = collections.defaultdict(list)
    for d in dane:
        grupy[d[1]].append(d)
    grupy["WSZYSTKIE"] = dane

    for rfn in sorted(grupy, key=lambda k: (k == "WSZYSTKIE", k)):
        pod = grupy[rfn]
        per = collections.defaultdict(lambda: {"nagrody": [], "poprawy": []})
        for _, _, akcja, nagroda, _, popr in pod:
            per[akcja]["nagrody"].append(nagroda)
            per[akcja]["poprawy"].append(popr)
        akcje = sorted(a for a in per if len(per[a]["nagrody"]) >= MIN_N_AKCJI)
        print(f"\n=== reward_fn = {rfn}   n = {len(pod)}, "
              f"akcji z n >= {MIN_N_AKCJI}: {len(akcje)}")
        if len(akcje) < 3:
            print("  za malo akcji, zeby porownywac rankingi")
            wynik["per_nagroda"][rfn] = {"n": len(pod), "akcje": len(akcje),
                                         "uwaga": "za malo akcji"}
            continue

        post = {a: srednia_posteriora(per[a]["nagrody"], rfn) for a in akcje}
        print(f"{'akcja':>22}{'n':>6}{'posterior':>11}" +
              "".join(f"{'P(>=' + f'{p:.3f}' + ')':>14}" for p in PROGI))
        for a in sorted(akcje, key=lambda x: -post[x]):
            pr = [float(np.mean(np.asarray(per[a]["poprawy"]) >= p)) for p in PROGI]
            print(f"{a:>22}{len(per[a]['nagrody']):>6}{post[a]:>11.4f}" +
                  "".join(f"{v:>14.3f}" for v in pr))

        wpis = {"n": len(pod), "akcje": len(akcje),
                "argmax_posterioru": max(akcje, key=lambda a: post[a]), "progi": {}}
        print(f"  argmax posterioru: {wpis['argmax_posterioru']}")
        for p in PROGI:
            pr = {a: float(np.mean(np.asarray(per[a]["poprawy"]) >= p)) for a in akcje}
            best = max(akcje, key=lambda a: pr[a])
            rho, pv = stats.spearmanr([post[a] for a in akcje], [pr[a] for a in akcje])
            zgoda = best == wpis["argmax_posterioru"]
            print(f"  Delta_min = {p:.3f}: argmax poprawy = {best:<22} "
                  f"{'ZGODA' if zgoda else 'ROZBIEZNOSC'}   rho_S = {rho:+.3f} (p = {pv:.3f})")
            wpis["progi"][f"{p:.3f}"] = {"argmax_poprawy": best, "zgoda": bool(zgoda),
                                         "rho_s": None if rho != rho else round(float(rho), 3),
                                         "p_value": None if pv != pv else round(float(pv), 4)}
        wynik["per_nagroda"][rfn] = wpis

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(wynik, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"\nzapisane: {out}")


if __name__ == "__main__":
    main()
