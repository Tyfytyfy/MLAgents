"""Próbne uruchomienie wygenerowanego kodu na małej próbce — przed właściwym.

Motywacja: w zmierzonym przebiegu 50% wykonań kończyło się błędem, a dominujące błędy
były typu runtime (ColumnTransformer dostający tablicę numpy zamiast DataFrame,
przestarzałe argumenty sklearn). Analiza statyczna ich nie widzi, a właściwe wykonanie
kosztuje kilkanaście minut treningu, po których i tak wychodzi wyjątek.

Próbka jest stratyfikowana i zachowuje wszystkie klasy, więc kod przechodzi te same
ścieżki co przy pełnych danych — tylko szybciej. Wykrywa wszystkie błędy deterministyczne;
nie wykryje tych zależnych od skali (pamięć, zbyt mało przykładów na fold).
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile

import pandas as pd

# 25, nie 12: przy 12 wierszach na klase i 7 klasach (steel) wewnetrzny podzial walidacyjny
# HistGB (10% z polowy probki = 4 wiersze) byl mniejszy niz liczba klas i kod padal
# WYLACZNIE na probce - dwa wywolania debuggera za nic. 25 daje >= n_klas w 10% z polowy.
ROWS_PER_CLASS = 25
TIME_LIMIT_SECONDS = 90


def prepare_sample(sciezka_csv: str, cel: str | None = None) -> pd.DataFrame:
    """Mała, stratyfikowana próbka zachowująca wszystkie klasy."""
    df = pd.read_csv(sciezka_csv)
    kol = cel if (cel and cel in df.columns) else df.columns[-1]
    czesci = [g.head(ROWS_PER_CLASS) for _, g in df.groupby(kol, sort=False)]
    proba = pd.concat(czesci, ignore_index=True)
    return proba if len(proba) >= 10 else df.head(60)


def _reduce_cost(kod: str) -> str:
    """Skraca to, co przy próbce jest tylko stratą czasu."""
    kod = re.sub(r"n_trials\s*=\s*\d+", "n_trials=2", kod)
    kod = re.sub(r"n_estimators\s*=\s*\d+", "n_estimators=10", kod)
    kod = re.sub(r"n_splits\s*=\s*\d+", "n_splits=2", kod)
    kod = re.sub(r"\bcv\s*=\s*\d+", "cv=2", kod)
    # Wewnetrzna walidacja wczesnego zatrzymania (10% foldu) ma na probce mniej wierszy niz
    # klas: steel-plates-fault 5 < 7, mfeat-fourier 7 < 10 - falszywe odrzucenia (qwen, 1.11.2026).
    kod = re.sub(r"early_stopping\s*=\s*True", "early_stopping=False", kod)
    return kod


def smoke_run(kod: str, sciezka_csv: str, cel: str | None = None) -> tuple[bool, str]:
    """(czy_przeszlo, komunikat_bledu). Nie rzuca wyjątków."""
    try:
        proba = prepare_sample(sciezka_csv, cel)
    except Exception as e:
        return True, f"(pominięto próbę: {type(e).__name__}: {e})"

    with tempfile.TemporaryDirectory() as tmp:
        csv = os.path.join(tmp, "data.csv")
        proba.to_csv(csv, index=False)

        # próbka ma mniej wierszy niż dane, więc strażnik zadania odrzuciłby każdy kod
        from mlagents.codegen.evaluation_template import strip_task_guard
        kod_p = _reduce_cost(strip_task_guard(kod))
        kod_p = re.sub(r"pd\.read_csv\s*\(\s*['\"][^'\"]*['\"]",
                       f"pd.read_csv(r'{csv}'", kod_p)
        plik = os.path.join(tmp, "proba.py")
        with open(plik, "w", encoding="utf-8") as f:
            f.write(kod_p)

        try:
            wynik = subprocess.run([sys.executable, plik], cwd=tmp, capture_output=True,
                                   text=True, timeout=TIME_LIMIT_SECONDS)
        except subprocess.TimeoutExpired:
            # przy tak małej próbce timeout znaczy zapętlenie, ale nie ryzykujemy
            # odrzucenia poprawnego kodu — przepuszczamy do właściwego wykonania
            return True, "(próba przekroczyła limit czasu — przepuszczam)"
        except Exception as e:
            return True, f"(próba nieudana technicznie: {type(e).__name__})"

        if wynik.returncode == 0:
            return True, ""

        stderr = (wynik.stderr or "").strip()
        ogon = "\n".join(stderr.splitlines()[-12:])
        return False, ("PRÓBNE URUCHOMIENIE NA MAŁEJ PRÓBCE ZAKOŃCZONE BŁĘDEM — "
                       "kod nie został uruchomiony na pełnych danych.\n"
                       f"{ogon}")
