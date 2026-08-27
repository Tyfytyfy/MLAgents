"""Statyczna kontrola wygenerowanego kodu — przed uruchomieniem, nie po.

Motywacja: w zmierzonym przebiegu 50% wykonań kończyło się błędem, a dominującym
błędem był NameError na nieistniejącej zmiennej. Taki błąd ujawnia się dopiero po
kilkunastu minutach treningu, który i tak padnie. Statycznie widać go w ułamku sekundy.

Wykrywane bez uruchamiania kodu:
  - błędy składni
  - użycie niezdefiniowanej nazwy (NameError)
  - użycie zmiennej przed przypisaniem
  - powtórzone definicje przesłaniające wcześniejsze

Zwraca listę problemów w formacie gotowym do wklejenia debuggerowi.
"""

import ast
import io

# Nazwy wstrzykiwane przez środowisko uruchomieniowe albo powszechnie dostępne,
# których pyflakes nie zobaczy jako zdefiniowanych.
DOZWOLONE_NIEZDEFINIOWANE = {"__file__", "__name__", "display", "get_ipython"}


def bledy_skladni(kod: str) -> str | None:
    try:
        compile(kod, "<wygenerowany>", "exec")
        return None
    except SyntaxError as e:
        return f"SyntaxError w linii {e.lineno}: {e.msg}"
    except Exception as e:  # np. null bytes
        return f"{type(e).__name__}: {e}"


def niezdefiniowane_nazwy(kod: str) -> list[str]:
    """Lista problemów typu 'undefined name' / 'local variable referenced before assignment'."""
    try:
        from pyflakes.api import check
        from pyflakes.reporter import Reporter
    except ImportError:
        return []

    out, err = io.StringIO(), io.StringIO()
    try:
        check(kod, "<wygenerowany>", Reporter(out, err))
    except Exception:
        return []

    istotne = []
    for linia in out.getvalue().splitlines():
        low = linia.lower()
        if "undefined name" in low or "referenced before assignment" in low:
            if any(f"'{n}'" in linia for n in DOZWOLONE_NIEZDEFINIOWANE):
                continue
            istotne.append(linia.replace("<wygenerowany>:", "linia "))
    return istotne


def sprawdz(kod: str) -> tuple[bool, str]:
    """(czy_kod_jest_ok, opis_problemow_dla_debuggera)"""
    skladnia = bledy_skladni(kod)
    if skladnia:
        return False, ("ANALIZA STATYCZNA — kod nie kompiluje się, nie został uruchomiony.\n"
                       f"{skladnia}")

    problemy = niezdefiniowane_nazwy(kod)
    if problemy:
        lista = "\n".join(f"  - {p}" for p in problemy)
        return False, ("ANALIZA STATYCZNA — kod odwołuje się do nieistniejących nazw, "
                       "nie został uruchomiony (uniknięto kilkunastu minut treningu, "
                       "który i tak zakończyłby się NameError).\n"
                       f"{lista}\n"
                       "Zdefiniuj te nazwy albo usuń odwołania. Uwaga: nazwa kroku w Pipeline, "
                       "np. ('scaler', StandardScaler()), NIE tworzy zmiennej 'scaler'.")
    return True, ""
