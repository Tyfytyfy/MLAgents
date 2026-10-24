"""Czy akcja o najwyzszym posteriorze jest akcja najbardziej poprawiajaca? (zalozenie A5)

Twierdzenie 2 (docs/czytaj/11_zbieznosc_do_sprawdzenia.md) opiera gwarancje na PODLODZE
eksploracji: q = eta/K. Ta sama granica przechodzi dla dowolnego sterownika z podloga, wiec
nie mowi nic o Thompsonie. Zeby gwarancja byla O THOMPSONIE, potrzebne jest zalozenie:

  (A5)  k*_t in argmax_a E[r_a | stan]

Operacjonalizacja: czy akcja o najwyzszej sredniej posteriora poprawia rekord czesciej niz
pozostale. Dwa testy, bo pierwotny test z byl NIEUPRAWNIONY (oczekiwane licznosci rzedu 1,
zero w komorce):

  - dokladny test Fishera, jednostronny
  - test permutacyjny WEWNATRZ przebiegu: 88 iteracji pochodzi z 5 przebiegow, wiec
    efektywne n jest blizsze liczbie przebiegow; permutacja etykiet akcji w obrebie
    przebiegu zachowuje strukture czasowa i liczbe pociagniec

Oba z poprawka Bonferroniego x K, bo akcja "top" wybierana jest po fakcie z K akcji.

KLUCZOWE: --tylko-zgodne filtruje iteracje, w ktorych akcja ZAMOWIONA faktycznie zmienila
odcisk konfiguracji kodu. Bez tego filtru test przypisuje poprawe akcji, ktorej w jednej
trzeciej przypadkow nie wykonano (epsilon = 0,664, patrz analysis/epsilon_structure.py) -
czyli popelnia dokladnie ten blad, przed ktorym ostrzega glowna teza projektu.
Zastrzezenie: zgodnosc jest zmienna POZABIEGOWA, wiec warunkowanie na niej grozi
obciazeniem kolidera. Wynik z filtrem i bez niego nalezy podawac razem.

Uzycie:
  python -m analysis.assumption_a5 --zapas-max 0.15
  python -m analysis.assumption_a5 --zapas-max 0.15 --tylko-zgodne
"""

import argparse
import collections
import glob
import json
from pathlib import Path

import numpy as np
from scipy import stats

from analysis.compliance import executed_actions, last_code
from analysis.drift_form import MARGINES, sufity

PROGI = (0.005, 0.010, 0.020)
MIN_N_AKCJI = 5
N_PERM = 20000
K_AKCJI = 9          # do poprawki Bonferroniego: akcja "top" wybrana po fakcie


def obserwacje(sprawdzaj_zgodnosc: bool = False):
    """(zbior, przebieg, reward_fn, akcja, nagroda, zgodna, rekord_przed, poprawa).

    Akcja to `selected_strategy` z iteracji t-1, czyli ta, ktora dala metrics_iteration_t.
    Pole `executed_strategy` jest echem `selected_strategy` i nic nie wnosi - prawdziwa
    wykonana akcja wynika z odciskow kodu (analysis/compliance.py).
    """
    rows = []
    for run in sorted(glob.glob("results/controller_study/2026*")):
        for sol in Path(run).glob("solutions/*/*/"):
            log = sol / "strategy_log.jsonl"
            if not log.exists():
                continue
            sel, nagr, rfn = {}, {}, {}
            for line in open(log, encoding="utf-8"):
                e = json.loads(line)
                if e.get("selected_strategy"):
                    sel[e["iteration"]] = e["selected_strategy"]
                if e.get("reward") is not None:
                    nagr[e["iteration"]] = float(e["reward"])
                    rfn[e["iteration"]] = e.get("reward_fn", "?")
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
                if rekord is not None and (it - 1) in sel and it in nagr:
                    zgodna = None
                    if sprawdzaj_zgodnosc:
                        before, after = last_code(sol, it - 1), last_code(sol, it)
                        if before is not None and after is not None:
                            try:
                                zgodna = sel[it - 1] in executed_actions(before, after)
                            except Exception:
                                zgodna = None
                    rows.append((sol.name, f"{Path(run).name}/{sol.name}", rfn[it], sel[it - 1],
                                 nagr[it], zgodna, rekord, max(0.0, mets[it] - rekord)))
                rekord = mets[it] if rekord is None else max(rekord, mets[it])
    return rows


def srednia_posteriora(nagrody, rfn):
    """Srednia posteriora Beta po aktualizacjach ulamkowych, jak w thompson.py."""
    r = np.asarray(nagrody, dtype=float)
    norm = r if rfn == "paired_ei" else (r + 1.0) / 2.0
    return float((1.0 + np.clip(norm, 0.0, 1.0).sum()) / (2.0 + len(norm)))


def test_permutacyjny(runs, top, prog, rng):
    """H0: w obrebie przebiegu wyniki sa wymienialne miedzy akcjami."""
    def stat(asg):
        t = [p for lab, p in asg if lab]
        r = [p for lab, p in asg if not lab]
        if not t or not r:
            return np.nan
        return np.mean(np.asarray(t) >= prog) - np.mean(np.asarray(r) >= prog)

    s0 = stat([(a == top, p) for v in runs.values() for a, p in v])
    if s0 != s0:
        return np.nan, np.nan
    cnt = 0
    for _ in range(N_PERM):
        perm = []
        for v in runs.values():
            labs = np.array([a == top for a, _ in v])
            rng.shuffle(labs)
            perm += [(bool(l), p) for l, (_, p) in zip(labs, v)]
        s = stat(perm)
        if s == s and s >= s0:
            cnt += 1
    return s0, (cnt + 1) / (N_PERM + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/assumption_a5.json")
    ap.add_argument("--nagroda", default="paired_ei")
    ap.add_argument("--zapas-max", type=float, default=0.15)
    ap.add_argument("--tylko-zgodne", action="store_true",
                    help="tylko iteracje, w ktorych zamowiona akcja zmienila odcisk kodu")
    args = ap.parse_args()

    obs = obserwacje(sprawdzaj_zgodnosc=args.tylko_zgodne)
    suf = sufity()
    naj = {}
    for ds, _, _, _, _, _, rek, popr in obs:
        naj[ds] = max(naj.get(ds, 0.0), rek + popr)

    dane = []
    for ds, rid, rfn, akcja, nagroda, zgodna, rek, popr in obs:
        if rfn != args.nagroda:
            continue
        if args.tylko_zgodne and zgodna is not True:
            continue
        y_max = max(suf.get(ds, 0.0), naj.get(ds, 0.0) + MARGINES)
        zapas = y_max - rek
        if 1e-6 < zapas <= args.zapas_max:
            dane.append((rid, akcja, nagroda, popr))

    print(f"nagroda = {args.nagroda}, zapas <= {args.zapas_max}"
          f"{', TYLKO zgodne z kontraktem' if args.tylko_zgodne else ''}")
    print(f"n = {len(dane)}, przebiegow = {len({d[0] for d in dane})}, "
          f"zbiorow = {len({d[0].rsplit('/', 1)[-1] for d in dane})}")
    if len(dane) < 10:
        print("za malo danych")
        return

    per = collections.defaultdict(lambda: {"nagrody": [], "poprawy": []})
    for _, akcja, nagroda, popr in dane:
        per[akcja]["nagrody"].append(nagroda)
        per[akcja]["poprawy"].append(popr)
    akcje = [a for a in per if len(per[a]["nagrody"]) >= MIN_N_AKCJI]
    post = {a: srednia_posteriora(per[a]["nagrody"], args.nagroda) for a in akcje}
    top = max(akcje, key=lambda a: post[a])
    print(f"\nargmax posterioru: {top}   (akcji z n >= {MIN_N_AKCJI}: {len(akcje)})")
    print(f"{'akcja':>22}{'n':>6}{'posterior':>11}" +
          "".join(f"{f'P(>={p:.3f})':>13}" for p in PROGI))
    for a in sorted(akcje, key=lambda x: -post[x]):
        pr = [np.mean(np.asarray(per[a]["poprawy"]) >= p) for p in PROGI]
        print(f"{a:>22}{len(per[a]['nagrody']):>6}{post[a]:>11.4f}" +
              "".join(f"{v:>13.3f}" for v in pr))

    runs = collections.defaultdict(list)
    for rid, akcja, _, popr in dane:
        runs[rid].append((akcja, popr))
    rng = np.random.default_rng(0)
    wynik = {"nagroda": args.nagroda, "zapas_max": args.zapas_max,
             "tylko_zgodne": args.tylko_zgodne, "n": len(dane),
             "przebiegow": len(runs), "argmax_posterioru": top, "progi": {}}

    print(f"\n{'Delta_min':>10}{'top':>10}{'reszta':>10}{'Fisher p':>11}{'xK':>8}"
          f"{'perm p':>10}{'xK':>8}")
    for prog in PROGI:
        a = sum(1 for _, ak, _, pp in dane if ak == top and pp >= prog)
        b = sum(1 for _, ak, _, _ in dane if ak == top) - a
        c = sum(1 for _, ak, _, pp in dane if ak != top and pp >= prog)
        d = sum(1 for _, ak, _, _ in dane if ak != top) - c
        pf = stats.fisher_exact([[a, b], [c, d]], alternative="greater")[1]
        _, pp_ = test_permutacyjny(runs, top, prog, rng)
        print(f"{prog:>10.3f}{f'{a}/{a + b}':>10}{f'{c}/{c + d}':>10}{pf:>11.4f}"
              f"{min(1, pf * K_AKCJI):>8.3f}{pp_:>10.4f}{min(1, pp_ * K_AKCJI):>8.3f}")
        wynik["progi"][f"{prog:.3f}"] = {
            "top": f"{a}/{a + b}", "reszta": f"{c}/{c + d}",
            "fisher_p": round(float(pf), 5), "fisher_bonf": round(min(1, float(pf) * K_AKCJI), 4),
            "perm_p": round(float(pp_), 5), "perm_bonf": round(min(1, float(pp_) * K_AKCJI), 4)}

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(wynik, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"\nzapisane: {out}")


if __name__ == "__main__":
    main()
