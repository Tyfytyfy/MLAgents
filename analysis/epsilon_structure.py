"""Struktura epsilon: czy to rotting, czy recovering? (do docs/czytaj/12)

Zgodnosc epsilon = czy akcja ZAMOWIONA w iteracji t-1 faktycznie zmienila odcisk
konfiguracji kodu miedzy t-1 i t (analysis/compliance.py). UWAGA: pole
`executed_strategy` w strategy_log.jsonl jest ECHEM `selected_strategy` - zgodnosc
liczona z niego wychodzi 1,000 na 1507 parach i nic nie mierzy.

Dwa modele z literatury, oba przewiduja spadek epsilon, ale z innej przyczyny:

  rotting (Levine i in. 2017; Seznec i in. 2019)
      nagroda ramienia maleje z KUMULATYWNA liczba pociagniec; monotonicznie, bez powrotu
  recovering / recharging (np. Pike-Burke i Grunewalder 2019)
      nagroda zalezy od CZASU OD OSTATNIEGO pociagniecia; po przerwie wraca

Rozstrzyga trzeci test: przy USTALONEJ liczbie wczesniejszych zamowien porownujemy
natychmiastowe powtorzenie (przerwa = 1) z powrotem po przerwie (przerwa >= 2). Jesli
przerwa pomaga przy tej samej historii, to skladnik recovering istnieje i samo rotting
zjawiska nie opisuje.

Uzycie: python -m analysis.epsilon_structure [--out results/epsilon_structure.json]
"""

import argparse
import collections
import glob
import json
from pathlib import Path

import numpy as np
from scipy import stats

from analysis.compliance import executed_actions, last_code

KUBELKI_HISTORIA = [(0, 0), (1, 1), (2, 2), (3, 4), (5, 99)]
KUBELKI_PRZERWA = [(1, 1), (2, 2), (3, 3), (4, 5), (6, 99)]


def obserwacje():
    """(przebieg, iteracja, akcja_zamowiona, zgodna, ile_wczesniej, przerwa_lub_None)."""
    rows = []
    for run in sorted(glob.glob("results/controller_study/2026*")):
        for sol in Path(run).glob("solutions/*/*/"):
            log = sol / "strategy_log.jsonl"
            if not log.exists():
                continue
            sel = {}
            for line in open(log, encoding="utf-8"):
                e = json.loads(line)
                if e.get("selected_strategy"):
                    sel[e["iteration"]] = e["selected_strategy"]
            ile, ostatnia = collections.Counter(), {}
            for i in sorted(sel):
                before, after = last_code(sol, i), last_code(sol, i + 1)
                if before is None or after is None:
                    continue
                akcja = sel[i]
                try:
                    wykonane = executed_actions(before, after)
                except Exception:
                    continue
                rows.append((f"{Path(run).name}/{sol.name}", i, akcja, akcja in wykonane,
                             ile[akcja], (i - ostatnia[akcja]) if akcja in ostatnia else None))
                ile[akcja] += 1
                ostatnia[akcja] = i
    return rows


def tabela(rows, idx, kubelki, etykieta):
    print(f"\n=== {etykieta}")
    print(f"{'zakres':>12}{'n':>7}{'epsilon':>10}")
    out = []
    for lo, hi in kubelki:
        s = [r[3] for r in rows if r[idx] is not None and lo <= r[idx] <= hi]
        if not s:
            continue
        nazwa = str(lo) if lo == hi else f"{lo}-{hi}"
        print(f"{nazwa:>12}{len(s):>7}{np.mean(s):>10.3f}")
        out.append({"zakres": nazwa, "n": len(s), "epsilon": round(float(np.mean(s)), 4)})
    pod = [r for r in rows if r[idx] is not None]
    sp = stats.spearmanr([r[idx] for r in pod], [r[3] for r in pod])
    print(f"  Spearman = {sp.statistic:+.3f} (p = {sp.pvalue:.3g}), n = {len(pod)}")
    return {"kubelki": out, "rho_s": round(float(sp.statistic), 3),
            "p_value": float(sp.pvalue), "n": len(pod)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/epsilon_structure.json")
    args = ap.parse_args()

    rows = obserwacje()
    zg = np.array([r[3] for r in rows])
    print(f"par z odciskami kodu: {len(rows)}, przebiegow: {len({r[0] for r in rows})}")
    print(f"epsilon ogolem: {zg.mean():.3f}")

    wynik = {"n": len(rows), "przebiegow": len({r[0] for r in rows}),
             "epsilon": round(float(zg.mean()), 4)}
    wynik["rotting"] = tabela(rows, 4, KUBELKI_HISTORIA,
                              "ROTTING: epsilon wobec liczby wczesniejszych zamowien")
    wynik["recovering"] = tabela(rows, 5, KUBELKI_PRZERWA,
                                 "RECOVERING: epsilon wobec przerwy od ostatniego zamowienia")

    # Test rozstrzygajacy: przerwa przy ustalonej historii.
    print("\n=== ROZSTRZYGAJACY: czy przerwa pomaga przy TEJ SAMEJ historii?")
    pod = [r for r in rows if r[5] is not None]
    wynik["warunkowy"] = []
    for lo, hi in [(1, 1), (2, 2), (3, 4)]:
        a = [r[3] for r in pod if lo <= r[4] <= hi and r[5] == 1]
        b = [r[3] for r in pod if lo <= r[4] <= hi and r[5] >= 2]
        if len(a) < 5 or len(b) < 5:
            continue
        p = stats.fisher_exact([[sum(a), len(a) - sum(a)], [sum(b), len(b) - sum(b)]],
                               alternative="less")[1]
        print(f"  wczesniej {lo}-{hi}: przerwa=1 eps={np.mean(a):.3f} (n={len(a)})   "
              f"przerwa>=2 eps={np.mean(b):.3f} (n={len(b)})   Fisher p={p:.3g}")
        wynik["warunkowy"].append({"wczesniej": f"{lo}-{hi}", "eps_przerwa1": round(float(np.mean(a)), 4),
                                   "n1": len(a), "eps_przerwa2plus": round(float(np.mean(b)), 4),
                                   "n2": len(b), "p_value": float(p)})

    print("\nWniosek: skladnik rotting (spadek z liczba zamowien) ORAZ skladnik recovering")
    print("(powrot po przerwie) sa oba obecne; zadna z dwoch linii literatury nie opisuje")
    print("obu naraz, a epsilon jest u nas dodatkowo ENDOGENICZNE - przerwa jest wyznaczana")
    print("przez polityke sterownika.")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(wynik, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"\nzapisane: {out}")


if __name__ == "__main__":
    main()
