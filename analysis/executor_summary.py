"""Podsumowanie przebiegow jednego wykonawcy (modelu jezykowego): wynik, czas do celu, epsilon, p.

Liczby z jednego skryptu, z zapisanych logow, bez recznego przepisywania:

- **wynik**: punkt startowy (sonda portfelowa), najlepszy wynik selekcyjny, ocena raportowa
  na foldach NIEUZYWANYCH do selekcji (5 seedow) i zysk petli nad sonda;
- **tau**: pierwsza iteracja (numer z logu strategii, 0 = sonda), w ktorej wynik osiagnal cel
  z konfiguracji zbioru (dok. 14 §1); value_history pomija iteracje z bledem wykonania,
  wiec jej indeks NIE jest numerem iteracji;
- **blad**: iteracje, w ktorych kod sie wywrocil (brak wyniku albo wynik 0), bez duplikatow;
- **epsilon** (zgodnosc, Z2): odsetek iteracji, w ktorych zamowiona akcja jest w ocenianym
  kodzie (ostatnia rewizja iteracji, wobec lidera), z przedzialem Wilsona 95%;
- **p** (Z3): odsetek zgodnych iteracji, ktore pobily rekord, przy progach Delta = 0, 0,005,
  0,010 (dok. 14 §9.2: progi pod szumem mierza czesciowo szum);
- **wskazniki kanalu F0** (dok. 14 §8): iteracje bez zadnej zmiany wobec lidera, kod
  identyczny z poprzednim, duplikaty.

Uzycie:
    python -m analysis.executor_summary results/controller_study/haiku55_nostop
    python -m analysis.executor_summary <katalog> --by-action
"""

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import yaml

from mlagents.paths import SUITE_CC18

PROGI = (0.0, 0.005, 0.010)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def cel_zbioru(nazwa: str) -> float | None:
    """Cel y* z konfiguracji: 'Accuracy of X%' z objective, inaczej reference_metrics."""
    sciezka = Path(SUITE_CC18) / nazwa / "config.yaml"
    if not sciezka.exists():
        return None
    cfg = yaml.safe_load(sciezka.read_text(encoding="utf-8"))
    m = re.search(r"[Aa]ccuracy of (\d+(?:\.\d+)?)\s*%", cfg.get("objective", ""))
    if m:
        return float(m.group(1)) / 100
    return (cfg.get("reference_metrics") or {}).get("accuracy")


def czytaj_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def iteracje(katalog_zbioru: Path) -> list[dict]:
    """Jedna pozycja na iteracje >= 1: zamowiona akcja, zgodnosc, wynik, rekord przed."""
    zgodnosc = {}
    for r in czytaj_jsonl(katalog_zbioru / "compliance_log.jsonl"):
        zgodnosc[r["iteration"]] = r                  # ostatnia rewizja = oceniany kod
    nagrody = {r["iteration"]: r for r in czytaj_jsonl(katalog_zbioru / "strategy_log.jsonl")
               if "executed_strategy" in r}
    out = []
    for it in sorted(set(zgodnosc) & set(nagrody)):
        z, n = zgodnosc[it], nagrody[it]
        out.append({
            "iteration": it, "requested": z["requested"], "compliant": z["compliant"],
            "nothing_changed": z["nothing_changed"], "identical": z["identical_to_previous"],
            "duplicate": z["duplicate"], "revision": z["revision"],
            "value": n.get("current_value"), "best_before": n.get("best_value"),
        })
    return out


def podsumuj(katalog: Path, po_akcjach: bool) -> None:
    rekordy = {}
    for f in sorted(katalog.rglob("runs_*.jsonl")):
        for r in czytaj_jsonl(f):
            if r.get("status") == "success":
                rekordy[(r["dataset"], r["seed"])] = (r, f.parent)

    print(f"Katalog: {katalog}   przebiegow zakonczonych: {len(rekordy)}\n")
    print(f"{'zbior':24} {'seed':>4} {'it':>3} {'sonda':>6} {'best':>6} {'raport':>13} "
          f"{'zysk':>6} {'cel':>6} {'tau':>4}  {'eps (zgodne/n)':>16}  {'p@0':>5} {'p@.005':>6} "
          f"{'p@.01':>6}  {'nic':>3} {'ident':>5} {'dup':>3} {'blad':>4}")
    pula = defaultdict(int)
    akcje = defaultdict(lambda: defaultdict(int))
    for (zbior, seed), (r, wyniki) in sorted(rekordy.items()):
        kat = next((wyniki / "solutions").glob(f"*_seed{seed}/{zbior}"), None)
        its = iteracje(kat) if kat else []
        cel = cel_zbioru(zbior)
        hist = r.get("value_history") or []
        osiagniete = ([0] if hist and cel is not None and hist[0] is not None and hist[0] >= cel
                      else [])
        osiagniete += [i["iteration"] for i in its if cel is not None and i["value"]
                       and i["value"] >= cel]
        tau = min(osiagniete) if osiagniete else None
        blad = sum(1 for i in its if not i["value"] and not i["duplicate"])
        oceniane = [i for i in its if i["compliant"] is not None]
        zg = [i for i in oceniane if i["compliant"]]
        pop = {d: sum(1 for i in zg if i["value"] is not None and i["best_before"] is not None
                      and i["value"] > i["best_before"] + d) for d in PROGI}
        nic = sum(bool(i["nothing_changed"]) for i in its)
        ident = sum(bool(i["identical"]) for i in its)
        dup = sum(bool(i["duplicate"]) for i in its)
        lo, hi = wilson(len(zg), len(oceniane))
        p_ = {d: (pop[d] / len(zg) if zg else float("nan")) for d in PROGI}
        rap = r.get("report_mean")
        raport = (f"{rap:6.4f}±{(r.get('report_std') or 0):.4f}" if rap else "brak")
        print(f"{zbior[:24]:24} {seed:>4} {len(its):>3} {r.get('portfolio_best') or 0:6.4f} "
              f"{r['best_value']:6.4f} {raport:>13} "
              f"{r['best_value'] - (r.get('portfolio_best') or 0):+6.3f} "
              f"{cel if cel is not None else float('nan'):6.4f} "
              f"{tau if tau is not None else '-':>4}  "
              f"{len(zg):>3}/{len(oceniane):<3} [{lo:.2f},{hi:.2f}]  "
              f"{p_[0.0]:5.2f} {p_[0.005]:6.2f} {p_[0.010]:6.2f}  {nic:>3} {ident:>5} {dup:>3} {blad:>4}")
        pula["blad"] += blad
        pula["n"] += len(oceniane)
        pula["zg"] += len(zg)
        pula["nic"] += nic
        pula["its"] += len(its)
        for d in PROGI:
            pula[f"pop{d}"] += pop[d]
        for i in oceniane:
            a = akcje[i["requested"]]
            a["n"] += 1
            a["zg"] += int(bool(i["compliant"]))
            if i["compliant"] and i["value"] is not None and i["best_before"] is not None:
                a["pop0"] += int(i["value"] > i["best_before"])
                a["pop005"] += int(i["value"] > i["best_before"] + 0.005)

    if pula["n"]:
        lo, hi = wilson(pula["zg"], pula["n"])
        print(f"\nRAZEM: eps = {pula['zg']}/{pula['n']} = {pula['zg'] / pula['n']:.3f} "
              f"[{lo:.3f}, {hi:.3f}]")
        for d in PROGI:
            k = pula[f"pop{d}"]
            lo, hi = wilson(k, pula["zg"])
            print(f"       p (Delta = {d:.3f}) = {k}/{pula['zg']} = "
                  f"{k / pula['zg'] if pula['zg'] else float('nan'):.3f} [{lo:.3f}, {hi:.3f}]")
        print(f"       iteracje bez zadnej zmiany wobec lidera: {pula['nic']}/{pula['its']}")
        print(f"       iteracje z bledem wykonania: {pula['blad']}/{pula['its']}")

    if po_akcjach and akcje:
        print(f"\n{'akcja':22} {'n':>4} {'eps':>6} {'p@0':>6} {'p@.005':>7}")
        for a, v in sorted(akcje.items(), key=lambda kv: -kv[1]["n"]):
            print(f"{a:22} {v['n']:>4} {v['zg'] / v['n']:6.2f} "
                  f"{(v['pop0'] / v['zg'] if v['zg'] else float('nan')):6.2f} "
                  f"{(v['pop005'] / v['zg'] if v['zg'] else float('nan')):7.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("katalog")
    ap.add_argument("--by-action", action="store_true", help="tabela epsilon i p dla kazdej akcji")
    a = ap.parse_args()
    podsumuj(Path(a.katalog), a.by_action)
