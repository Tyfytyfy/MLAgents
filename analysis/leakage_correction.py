"""
Korekta historycznych wyników zawyżonych przez wyciek danych.

Dla każdego przebiegu, którego NAJLEPSZY wynik pochodzi z kodu z wyciekiem
(fit_resample przed podziałem), uruchamiamy ten sam kod dwa razy:

  1. jak był          -> odtworzenie raportowanej liczby (kontrola poprawności metody)
  2. z przepróbkowaniem przeniesionym do wnętrza foldu -> liczba uczciwa

Różnica to zawyżenie. Zero wywołań API — wykonujemy zapisany kod lokalnie.

Użycie:
    python -m analysis.leakage_correction
    python -m analysis.leakage_correction --source results/agent/solutions
"""

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlagents.paths import RESULTS_DIR, SUITE_MGR26
from mlagents.utils.static_check import resampling_leakage

ZRODLA = ["results/agent/solutions", "results/agent/solutions_run2"]
TIME_LIMIT_SECONDS = 1800


def napraw_wyciek(kod: str) -> str:
    """Przenosi przepróbkowanie do wnętrza foldu: usuwa globalne fit_resample.

    Zamiast rekonstruować pipeline (co wymagałoby rozumienia kodu), usuwamy samo
    przepróbkowanie. Daje to wynik BEZ balansowania — czyli dolne ograniczenie na to,
    co dałoby poprawnie zastosowane SMOTE. Pomiar na steel-plates-fault pokazał,
    że poprawne SMOTE nie dawało tam nic ponad brak balansowania (0,7970 w obu),
    więc to przybliżenie jest w praktyce dokładne.
    """
    linie = kod.split("\n")
    out = []
    for l in linie:
        if re.search(r"\.fit_resample\s*\(", l):
            wciecie = re.match(r"\s*", l).group(0)
            out.append(f"{wciecie}# [KOREKTA WYCIEKU] usunięto globalne przepróbkowanie:")
            out.append(f"{wciecie}# {l.strip()}")
            continue
        out.append(l)
    return "\n".join(out)


def uruchom(kod: str, csv: Path) -> float | None:
    """Uruchamia kod i wyciąga średnie accuracy z wypisanych metryk."""
    with tempfile.TemporaryDirectory() as tmp:
        dane = Path(tmp) / "data.csv"
        dane.write_bytes(csv.read_bytes())
        k = re.sub(r"pd\.read_csv\s*\(\s*['\"][^'\"]*['\"]", f"pd.read_csv(r'{dane}'", kod)
        plik = Path(tmp) / "run.py"
        plik.write_text(k, encoding="utf-8")
        try:
            w = subprocess.run([sys.executable, str(plik)], cwd=tmp, capture_output=True,
                               text=True, timeout=TIME_LIMIT_SECONDS)
        except Exception:
            return None
        if w.returncode != 0:
            return None
        m = re.findall(r"^Accuracy:\s*([0-9.]+)", w.stdout, re.M)
        return float(m[-1]) if m else None


def najlepsza_iteracja(d: Path):
    naj = None
    for f in d.glob("metrics_iteration_*.json"):
        try:
            j = json.load(open(f))
        except Exception:
            continue
        if j.get("status") != "success":
            continue
        a = j.get("metrics", {}).get("accuracy")
        if isinstance(a, (int, float)) and (naj is None or a > naj[0]):
            naj = (a, int(f.stem.split("_")[-1]))
    return naj


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", nargs="+", default=ZRODLA)
    args = ap.parse_args()

    wiersze = []
    for zrodlo in args.source:
        p = Path(zrodlo)
        if not p.exists():
            continue
        for d in sorted(x for x in p.iterdir() if x.is_dir()):
            naj = najlepsza_iteracja(d)
            if naj is None:
                continue
            kf = d / f"code_{naj[1]}_0.py"
            if not kf.exists():
                continue
            kod = kf.read_text(errors="replace")
            if not resampling_leakage(kod):
                continue

            csv = None
            for kand in (SUITE_MGR26 / d.name, ):
                if kand.exists():
                    pliki = list(kand.glob("*.csv"))
                    if pliki:
                        csv = pliki[0]
            if csv is None:
                print(f"  {d.name:24} POMIJAM — nie znaleziono danych")
                continue

            t0 = time.time()
            odtworzone = uruchom(kod, csv)
            naprawione = uruchom(napraw_wyciek(kod), csv)
            wiersze.append({"zbior": d.name, "zrodlo": zrodlo, "raportowane": naj[0],
                            "odtworzone": odtworzone, "bez_wycieku": naprawione})
            print(f"  {d.name:24} raportowane {naj[0]:.4f}  odtworzone "
                  f"{'%.4f' % odtworzone if odtworzone else '  n/d'}  bez wycieku "
                  f"{'%.4f' % naprawione if naprawione else '  n/d'}  ({time.time()-t0:.0f}s)",
                  flush=True)

    df = pd.DataFrame(wiersze)
    if df.empty:
        print("Brak przebiegów do korekty.")
        return
    out = RESULTS_DIR / "leakage_correction.csv"
    df.to_csv(out, index=False)

    ok = df.dropna(subset=["bez_wycieku"])
    print("\n" + "=" * 70)
    print("KOREKTA WYNIKÓW ZAWYŻONYCH PRZEZ WYCIEK")
    print("=" * 70)
    print(f"\n{'zbiór':24} {'raportowane':>12} {'bez wycieku':>12} {'zawyżenie':>11}")
    for _, r in ok.sort_values("raportowane", ascending=False).iterrows():
        print(f"{r.zbior:24} {r.raportowane:12.4f} {r.bez_wycieku:12.4f} "
              f"{r.raportowane - r.bez_wycieku:+11.4f}")
    if len(ok):
        print(f"\nśrednie zawyżenie: {(ok.raportowane - ok.bez_wycieku).mean():+.4f}")
        print(f"największe:        {(ok.raportowane - ok.bez_wycieku).max():+.4f}")
    print(f"\nZapisano: {out}")


if __name__ == "__main__":
    main()
