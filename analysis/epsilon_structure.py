"""Struktura epsilon: czy to rotting, czy recovering? (do docs/czytaj/12)

Zgodnosc epsilon = czy akcja ZAMOWIONA w iteracji t-1 faktycznie zmienila odcisk
konfiguracji kodu. UWAGA 1: pole `executed_strategy` w strategy_log.jsonl jest ECHEM
`selected_strategy` - zgodnosc liczona z niego wychodzi 1,000 na 1507 parach i nic nie mierzy.

UWAGA 2 [poprawka po recenzji]: punktem odniesienia jest LIDER (najlepszy udany kod do
iteracji t-1), nie iteracja poprzednia - bo od lidera startuje generator. Pierwsza wersja
tego skryptu porownywala z iteracja poprzednia i mylila POWROT DO LIDERA z brakiem zmiany,
co zanizalo epsilon z 0,771 na 0,664 i ZAWYZALO oba efekty ponizej. analysis/compliance.py
dokumentuje ten wybor od poczatku; ten skrypt go wtedy zignorowal.

UWAGA 3: wartosci p ponizej sa ZAWYZONE. Iteracje sa zgrupowane w przebiegi i dodatkowo
dobrane przez polityke (Thompson zamawia akcje czesciej wtedy, gdy jest dobra). Nie wolno
ich podawac jako istotnosci bez testu permutacyjnego wewnatrz przebiegu.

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

from analysis.compliance import FIELD_TO_STRATEGY, executed_actions, last_code
from mlagents.control.strategy_contract import components

STRAT_TO_FIELD = {v: k for k, v in FIELD_TO_STRATEGY.items()}

KUBELKI_HISTORIA = [(0, 0), (1, 1), (2, 2), (3, 4), (5, 99)]
KUBELKI_PRZERWA = [(1, 1), (2, 2), (3, 3), (4, 5), (6, 99)]


def obserwacje():
    """(przebieg, iteracja, akcja, zgodna, ile_wczesniej, przerwa_lub_None, pole_juz)."""
    rows = []
    for run in sorted(glob.glob("results/controller_study/2026*")):
        for sol in sorted(Path(run).glob("solutions/*/*/")):
            log = sol / "strategy_log.jsonl"
            if not log.exists():
                continue
            req = {}
            for line in open(log, encoding="utf-8"):
                e = json.loads(line)
                if e.get("selected_strategy"):
                    req[e["iteration"] + 1] = e["selected_strategy"]
            acc = {}
            for mf in sol.glob("metrics_iteration_*.json"):
                m = json.load(open(mf, encoding="utf-8"))
                a = (m.get("metrics") or {}).get("accuracy")
                if m.get("status") == "success" and a is not None:
                    acc[int(mf.stem.rsplit("_", 1)[-1])] = float(a)
            ile, ostatnia = collections.Counter(), {}
            for it, akcja in sorted(req.items()):
                # punkt odniesienia: lider, nie iteracja poprzednia (UWAGA 2)
                done = [k for k in acc if k < it]
                best = max(done, key=lambda k: acc[k]) if done else it - 1
                before, after = last_code(sol, best), last_code(sol, it)
                if before is None or after is None:
                    continue
                try:
                    wykonane = executed_actions(before, after)
                except Exception:
                    continue
                # hipoteza alternatywna: czy pole, ktore ta akcja zmienia, JUZ jest ustawione
                pole = STRAT_TO_FIELD.get(akcja)
                juz = None
                if pole is not None:
                    try:
                        juz = bool(components(before).get(pole))
                    except Exception:
                        juz = None
                rows.append((f"{Path(run).name}/{sol.name}", it, akcja, akcja in wykonane,
                             ile[akcja], (it - 1 - ostatnia[akcja]) if akcja in ostatnia else None,
                             juz))
                ile[akcja] += 1
                ostatnia[akcja] = it - 1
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

    # --- hipoteza alternatywna: "zmiana juz jest w potoku" (zarzut z recenzji) ----------
    print("\n=== HIPOTEZA ALTERNATYWNA: czy pole, ktore akcja zmienia, JUZ jest ustawione")
    mp = [r for r in rows if r[6] is not None]
    A = [r[3] for r in mp if r[6]]
    B = [r[3] for r in mp if not r[6]]
    wynik["hipoteza_stanu"] = {}
    if len(A) >= 10 and len(B) >= 10:
        pf = stats.fisher_exact([[sum(A), len(A) - sum(A)], [sum(B), len(B) - sum(B)]],
                                alternative="less")[1]
        print(f"  pole JUZ ustawione: n={len(A):>5}  eps={np.mean(A):.3f}")
        print(f"  pole PUSTE:         n={len(B):>5}  eps={np.mean(B):.3f}")
        print(f"  Fisher jednostronny ('juz ustawione gorzej') p = {pf:.3g}")
        wynik["hipoteza_stanu"] = {"eps_juz": round(float(np.mean(A)), 4), "n_juz": len(A),
                                   "eps_puste": round(float(np.mean(B)), 4), "n_puste": len(B),
                                   "p_value": float(pf)}
        print("  czy rotting przezywa warunkowanie na stan pola:")
        for juz in (True, False):
            s = [r for r in mp if r[6] is juz]
            if len(s) < 30:
                continue
            sp = stats.spearmanr([r[4] for r in s], [r[3] for r in s])
            print(f"    pole {'ustawione' if juz else 'puste':>9}: n={len(s):>5}  "
                  f"rho = {sp.statistic:+.3f} (p = {sp.pvalue:.3g})")

    print("\nWniosek [po recenzji, OSLABIONY]: oba skladniki przezywaja poprawke punktu")
    print("odniesienia, ale slabiej (rotting -0,243 wobec -0,335; recovering +0,114 wobec")
    print("+0,305). Czesc efektu wyjasnia STAN POTOKU, nie pamiec kanalu: gdy pole jest juz")
    print("ustawione, eps = 0,713 wobec 0,802 dla pola pustego. Warunkowanie na stan pola")
    print("jest jednak warunkowaniem na zmienna pozabiegowa, wiec nie rozstrzyga.")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(wynik, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"\nzapisane: {out}")


if __name__ == "__main__":
    main()
