"""Czy poprawa jest STALA, czy PROPORCJONALNA do pozostalego zapasu?

Od tej odpowiedzi zalezy postac twierdzenia o zbieznosci (docs/czytaj/08_teoria.md rozdz. 12):

  addytywna:      P(poprawa >= Delta_min | k*) >= p, Delta_min stale
                  -> E[tau] <= ceil(e_0 / Delta_min) / q      (LINIOWA w 1/Delta_min)

  multiplikatywna: E[poprawa | k*] >= c * e_t, czyli spadek proporcjonalny do bledu
                  -> E[e_{t+1} | H_t] <= (1 - qc) e_t
                  -> E[tau] <= (1 + ln(e_0 / e_min)) / (qc)   (LOGARYTMICZNA)

Wersja multiplikatywna jest jakosciowo lepsza i - jesli dane ja potwierdza - przestaje byc
wygodnym zalozeniem, a staje sie ZMIERZONA wlasnoscia ukladu. To jest roznica miedzy
"zalozylismy, czego potrzebowalismy" a "zmierzylismy strukture i z niej wyprowadzilismy
granice" (twierdzenie o dryfie multiplikatywnym: Doerr, Johannsen, Winzen 2012).

Poszlaka, ktora kazala to sprawdzic: na poziomie ZBIOROW prawdopodobienstwo poprawy jest
niemal liniowa funkcja zapasu (Pearson 0,975, rozdz. 13). Tutaj sprawdzamy to na poziomie
POJEDYNCZYCH ITERACJI, gdzie zapas zmienia sie takze WEWNATRZ przebiegu, w miare jak rosnie
rekord - a to jest dokladnie zmiennosc, ktorej wymaga twierdzenie o dryfie.

Sufit zbioru: TabPFN z przesiewu, a gdy nasz system go przekroczyl - najlepszy zaobserwowany
wynik plus margines (na balance-scale system doszedl do 1,000 przy sufitcie TabPFN 0,987).

Uzycie: python -m analysis.drift_form [--out results/drift_form.json]
"""

import argparse
import csv
import glob
import json
from pathlib import Path

import numpy as np

MARGINES = 0.01      # sufit nie moze byc ponizej tego, co system juz osiagnal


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
    """(zbior, rekord_przed, poprawa) dla kazdej udanej iteracji z policzalnym rekordem."""
    rows = []
    for run in sorted(glob.glob("results/controller_study/2026*")):
        for sol in Path(run).glob("solutions/*/*/"):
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
                if rekord is not None:
                    rows.append((sol.name, rekord, max(0.0, mets[it] - rekord)))
                rekord = mets[it] if rekord is None else max(rekord, mets[it])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/drift_form.json")
    ap.add_argument("--kubelki", type=int, default=6)
    args = ap.parse_args()

    suf = sufity()
    obs = obserwacje()
    # sufit per zbior: nie nizej niz najlepszy zaobserwowany wynik + margines
    najlepszy = {}
    for ds, rek, popr in obs:
        najlepszy[ds] = max(najlepszy.get(ds, 0.0), rek + popr)
    dane = []
    for ds, rek, popr in obs:
        y_max = max(suf.get(ds, 0.0), najlepszy.get(ds, 0.0) + MARGINES)
        h = y_max - rek
        if h > 1e-6:
            dane.append((ds, h, popr))
    h = np.array([x[1] for x in dane])
    a = np.array([x[2] for x in dane])
    print(f"{len(obs)} iteracji z policzalnym rekordem, {len(dane)} z dodatnim zapasem, "
          f"{len({x[0] for x in dane})} zbiorow")
    print(f"zapas: mediana {np.median(h):.4f}, zakres {h.min():.4f}-{h.max():.4f}")
    print(f"poprawa: srednia {a.mean():.4f}, udzial dodatnich {np.mean(a > 0):.1%}")

    # --- model addytywny (stala) wobec multiplikatywnego (proporcjonalny do zapasu) --------
    c_add = float(a.mean())
    c_mul = float((h * a).sum() / (h * h).sum())          # regresja przez zero
    ss_tot = float(((a - a.mean()) ** 2).sum())
    r2_add = 0.0
    r2_mul = 1 - float(((a - c_mul * h) ** 2).sum()) / ss_tot if ss_tot > 0 else float("nan")
    print(f"\n=== dopasowanie")
    print(f"  addytywny   E[poprawa] = {c_add:.4f}                 R^2 = {r2_add:.3f} (z definicji)")
    print(f"  multiplikatywny E[poprawa] = {c_mul:.4f} * zapas     R^2 = {r2_mul:.3f}")

    # --- srednia poprawa w kubelkach zapasu: najbardziej przekonujacy dowod ----------------
    prog = np.quantile(h, np.linspace(0, 1, args.kubelki + 1))
    print(f"\n=== srednia poprawa wedlug zapasu ({args.kubelki} kubelkow po kwantylach)")
    print(f"{'zapas (zakres)':>22}{'n':>6}{'sr. zapas':>11}{'sr. poprawa':>13}"
          f"{'poprawa/zapas':>15}{'P(poprawa>0)':>14}")
    tab = []
    for i in range(args.kubelki):
        lo, hi = prog[i], prog[i + 1]
        m = (h >= lo) & (h <= hi if i == args.kubelki - 1 else h < hi)
        if m.sum() < 5:
            continue
        wiersz = {"zakres": [round(float(lo), 4), round(float(hi), 4)], "n": int(m.sum()),
                  "sr_zapas": float(h[m].mean()), "sr_poprawa": float(a[m].mean()),
                  "iloraz": float(a[m].mean() / h[m].mean()),
                  "P_poprawy": float(np.mean(a[m] > 0))}
        tab.append(wiersz)
        print(f"{f'{lo:.3f}-{hi:.3f}':>22}{m.sum():>6}{h[m].mean():>11.4f}"
              f"{a[m].mean():>13.4f}{wiersz['iloraz']:>15.3f}{wiersz['P_poprawy']:>14.2f}")

    # --- rozstrzygniecie ------------------------------------------------------------------
    from scipy.stats import spearmanr
    rho = float(spearmanr(h, a).statistic)
    ilorazy = [w["iloraz"] for w in tab]
    rozrzut = float(np.std(ilorazy) / np.mean(ilorazy)) if ilorazy else float("nan")
    print(f"\nkorelacja rangowa zapas-poprawa: {rho:.3f}")
    print(f"iloraz poprawa/zapas po kubelkach: {[round(x, 3) for x in ilorazy]}")
    print(f"  wzgledny rozrzut ilorazu: {rozrzut:.2f}  "
          f"(maly rozrzut = poprawa PROPORCJONALNA do zapasu, czyli postac multiplikatywna)")
    print(f"\nc (staly czynnik proporcjonalnosci) = {c_mul:.4f}")
    print(f"  przy q = eta*p/|A(D)| i e_0 = {h.max():.3f}, granica logarytmiczna to")
    print(f"  E[tau] <= (1 + ln(e_0/e_min)) / (q*c)")

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"n": len(dane), "c_addytywny": c_add, "c_multiplikatywny": c_mul,
                               "r2_multiplikatywny": r2_mul, "rho_zapas_poprawa": rho,
                               "kubelki": tab, "rozrzut_ilorazu": rozrzut},
                              indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nzapisane: {out}")


if __name__ == "__main__":
    main()
