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
import re
import io

# Nazwy wstrzykiwane przez środowisko uruchomieniowe albo powszechnie dostępne,
# których pyflakes nie zobaczy jako zdefiniowanych.
ALLOWED_UNDEFINED = {"__file__", "__name__", "display", "get_ipython"}


def syntax_errors(kod: str) -> str | None:
    try:
        compile(kod, "<wygenerowany>", "exec")
        return None
    except SyntaxError as e:
        return f"SyntaxError w linii {e.lineno}: {e.msg}"
    except Exception as e:  # np. null bytes
        return f"{type(e).__name__}: {e}"


def undefined_names(kod: str) -> list[str]:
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
            if any(f"'{n}'" in linia for n in ALLOWED_UNDEFINED):
                continue
            istotne.append(linia.replace("<wygenerowany>:", "linia "))
    return istotne


SAMPLER_PATTERN = r"(SMOTE|SMOTENC|ADASYN|RandomOverSampler|RandomUnderSampler|TomekLinks)\("


def resampling_leakage(kod: str) -> str | None:
    """Kontrola wycieku: najpierw analiza drzewa skladni, wzorce tekstowe jako zapas.

    Porownanie na 2374 zapisanych plikach wykazalo, ze sam detektor tekstowy mial
    60 falszywych negatywow (14,4% wyciekow, ktorych nie widzial). Dwie klasy:

      1. przeprobkowanie PO podziale, ale na calym X_train, po ktorym nastepuje
         walidacja krzyzowa - wzorzec sprawdzal tylko kolejnosc "fit_resample przed
         split", wiec ten przypadek przepuszczal, a jest najczestszy
      2. aliasowany import (`from imblearn.over_sampling import SMOTE as S`)

    Po dolozeniu AST detektor jest nadzbiorem tekstowego: zero rozbieznosci w druga
    strone na tych samych 2374 plikach. Wskaznik wyciekow w zapisanych przebiegach:
    17,5% wg wzorcow -> 20,1% wg drzewa skladni.
    """
    from mlagents.utils.ast_check import resampling_leakage_ast
    z_drzewa = resampling_leakage_ast(kod)
    if z_drzewa:
        return z_drzewa
    return _resampling_leakage_regex(kod)


def _resampling_leakage_regex(kod: str) -> str | None:
    """Czy przepróbkowanie jest wykonane PRZED podziałem na foldy.

    SMOTE tworzy syntetyczne punkty przez interpolację sąsiadów. Zastosowany przed
    podziałem, wstawia do foldu testowego punkty wygenerowane z danych treningowych —
    model zna wtedy odpowiedź. Zmierzone na steel-plates-fault: accuracy 0.9242
    zamiast 0.7970, czyli 12,7 pp zawyżenia. W zapisanych przebiegach dotyczyło to
    27,9% wygenerowanych plików i ok. jednej trzeciej raportowanych najlepszych wyników.
    """
    if not re.search(SAMPLER_PATTERN, kod or ""):
        return None
    m_fit = re.search(r"\.fit_resample\s*\(", kod)
    if not m_fit:
        return None                      # sampler wewnątrz Pipeline — poprawnie
    pozycje = [m.start() for m in (re.search(r"train_test_split\s*\(", kod),
                                   re.search(r"(?:skf|cv|kfold)\.split\s*\(", kod)) if m]
    if pozycje and m_fit.start() < min(pozycje):
        return ("wywołano .fit_resample() PRZED podziałem danych — to wprowadza wyciek "
                "i zawyża wynik (zmierzone: +12,7 pp na steel-plates-fault)")
    return None


CANONICAL_PROTOCOL_MARKER = "FIXED EVALUATION PROTOCOL"

TUNING_PATTERN = r"(study\.optimize|GridSearchCV|RandomizedSearchCV|BayesSearchCV)"


def inconsistent_validation_protocol(kod: str) -> str | None:
    """Czy raportowane metryki liczone są na danych użytych wcześniej do strojenia.

    Dwa warianty tej samej usterki, zmierzone na przebiegu 20260828_212631 (116 plików):

      30% — kod dzieli dane przez train_test_split, stroi hiperparametry na X_train,
            a końcową walidację krzyżową wykonuje na PEŁNYM X. Foldy testowe zawierają
            wtedy wiersze, na których wybrano hiperparametry.

      33% — kod stroi na X_train i raportuje walidację krzyżową też po X_train,
            nie sięgając po nietknięty X_test. Ten sam błąd w łagodniejszej postaci.

    Skutkiem jest nie tylko zawyżenie, ale i brak porównywalności: iteracje jednego
    przebiegu raportują liczby wyznaczone trzema różnymi protokołami, a pętla poprawy
    liczy z ich różnic nagrody.
    """
    kod = kod or ""
    if CANONICAL_PROTOCOL_MARKER in kod:
        return None          # protokół narzucony przez szablon — nie ma czego sprawdzać
    if not re.search(r"train_test_split\s*\(", kod):
        return None

    m_cv = re.search(r"(?:skf|cv|kfold|skfold)\.split\s*\(\s*(\w+)", kod)
    m_stroj = re.search(TUNING_PATTERN, kod)

    if m_cv and m_cv.group(1) in ("X", "X_full", "X_all", "X_scaled"):
        return ("walidacja krzyżowa wykonana na PEŁNYM zbiorze (`split(X, y)`), mimo że kod "
                "wcześniej dzieli dane przez train_test_split — foldy testowe zawierają "
                "wiersze treningowe")

    if m_stroj and not re.search(r"(?:accuracy_score|f1_score)\s*\(\s*y_test\b", kod):
        return ("hiperparametry wybrano przez strojenie, a końcowe metryki nie są liczone "
                "na nietkniętym X_test — raportowana wartość jest obciążona optymistycznie")

    return None


def check_code(kod: str) -> tuple[bool, str]:
    """(czy_kod_jest_ok, opis_problemow_dla_debuggera)"""
    skladnia = syntax_errors(kod)
    if skladnia:
        return False, ("ANALIZA STATYCZNA — kod nie kompiluje się, nie został uruchomiony.\n"
                       f"{skladnia}")

    przeciek = resampling_leakage(kod)
    if przeciek:
        return False, ("ANALIZA STATYCZNA — WYCIEK DANYCH, kod nie został uruchomiony.\n"
                       f"{przeciek}\n"
                       "Przepróbkowanie musi następować WEWNĄTRZ foldu walidacji. Użyj "
                       "imblearn.pipeline.Pipeline z krokiem samplera, albo wywołaj "
                       "fit_resample dopiero na danych treningowych każdego foldu.")

    from mlagents.utils.fit_leakage import supervised_fit_outside_folds
    poza_foldem = supervised_fit_outside_folds(kod) if CANONICAL_PROTOCOL_MARKER in (kod or "") else []
    if poza_foldem:
        lista = "\n".join(f"  - {p}" for p in poza_foldem)
        return False, ("ANALIZA STATYCZNA — WYCIEK DANYCH, kod nie został uruchomiony.\n"
                       f"{lista}\n"
                       "Kod dopasowuje coś z etykietami (y) na CAŁYCH danych, zanim protokół "
                       "podzieli je na foldy — etykiety foldu testowego wpływają na wynik. "
                       "Każdy krok uczony z y (SelectKBest, SelectFromModel, RFE, model do "
                       "rankingu cech, strojenie) musi być KROKIEM Pipeline'u przypisanego do "
                       "`model`, np. Pipeline([('select', SelectKBest(k=10)), ('classifier', ...)]). "
                       "Nie trenuj niczego na poziomie modułu; usuń też dopasowania diagnostyczne.")

    from mlagents.utils.fit_leakage import column_statistics_in_feature_engineering
    statystyki = (column_statistics_in_feature_engineering(kod)
                  if CANONICAL_PROTOCOL_MARKER in (kod or "") else [])
    if statystyki:
        lista = "\n".join(f"  - {p}" for p in statystyki)
        return False, ("ANALIZA STATYCZNA — WYCIEK DANYCH, kod nie został uruchomiony.\n"
                       f"{lista}\n"
                       "Sekcja FEATURE_ENGINEERING liczy statystykę kolumny (średnia, mediana, "
                       "wariancja, kwantyl, ranking) na CAŁYCH danych, razem z wierszami foldu "
                       "testowego. Dozwolone są tylko operacje w obrębie wiersza (np. "
                       "X['a'] / X['b'], X[cols].mean(axis=1)) i stałe progi z wiedzy dziedzinowej. "
                       "Próg albo wybór kolumn liczony z danych musi być transformerem "
                       "(fit/transform) w Pipeline'ie przypisanym do `model`.")

    protokol = inconsistent_validation_protocol(kod)
    if protokol:
        return False, ("ANALIZA STATYCZNA — NIEZGODNY PROTOKÓŁ WALIDACJI, kod nie został "
                       "uruchomiony.\n"
                       f"{protokol}\n"
                       "Wymagany protokół: podziel dane raz przez train_test_split, stroj "
                       "hiperparametry WYŁĄCZNIE na X_train (np. cross_val_score po X_train), "
                       "a końcowe metryki policz na X_test, który nie brał udziału w strojeniu. "
                       "Nie wykonuj walidacji krzyżowej po pełnym X po wcześniejszym podziale — "
                       "liczby z różnych iteracji przestają być porównywalne.")

    problemy = undefined_names(kod)
    if problemy:
        lista = "\n".join(f"  - {p}" for p in problemy)
        return False, ("ANALIZA STATYCZNA — kod odwołuje się do nieistniejących nazw, "
                       "nie został uruchomiony (uniknięto kilkunastu minut treningu, "
                       "który i tak zakończyłby się NameError).\n"
                       f"{lista}\n"
                       "Zdefiniuj te nazwy albo usuń odwołania. Uwaga: nazwa kroku w Pipeline, "
                       "np. ('scaler', StandardScaler()), NIE tworzy zmiennej 'scaler'.")
    return True, ""
