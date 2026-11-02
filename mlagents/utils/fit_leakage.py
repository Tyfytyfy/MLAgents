"""Dopasowanie na pelnych danych, zanim szablon podzieli je na foldy.

Staly protokol oceny trenuje `model` od zera w kazdym foldzie. Wszystko, co kod modelu
dopasowuje WCZESNIEJ, na poziomie modulu, widzi wiersze foldu testowego. Gdy takie
dopasowanie dostaje etykiety (SelectKBest(...).fit_transform(X, y),
SelectFromModel z lasem dopasowanym na X, y), etykiety testowe wplywaja na cechy i wynik
jest zawyzony. Zmierzone w pilotazu qwen na vehicle (1.11.2026): 2 z 14 iteracji.

Wywolania wewnatrz definicji funkcji i klas sie nie licza: to metody estymatora
(np. fit wlasnej reguly decyzyjnej), ktore szablon wola juz w obrebie foldu.
"""

import ast
import re

FIT_METHODS = {"fit", "fit_transform", "fit_resample"}
# funkcje oceniajace cechy po etykietach: wolane na calym X, y wybieraja kolumny wierszami
# foldu testowego. Zmierzone w Z1 na north-mini-code (vehicle, 2.11.2026): 63 z 63 plikow,
# `mutual_info_classif(X, y)` i wybor 80% kolumn przed foldami
LABEL_SCORE_FUNCTIONS = {"mutual_info_classif", "mutual_info_regression", "f_classif",
                         "f_regression", "r_regression", "chi2", "permutation_importance"}
# sekcje wstawiane przez szablon: tam dopasowanie jest w obrebie foldu
TEMPLATE_SECTIONS = ("PREDICTION", "FEATURE_IMPORTANCE", "DATA_SPLITTING", "MODEL_TRAINING")


def _template_lines(code: str) -> set[int]:
    lines, inside = set(), None
    for nr, line in enumerate(code.splitlines(), 1):
        m = re.match(r"\s*#\s*===\s*(\w+)_(START|END)\s*===", line)
        if m and m.group(1) in TEMPLATE_SECTIONS:
            inside = m.group(1) if m.group(2) == "START" else None
        elif inside:
            lines.add(nr)
    return lines


def _module_level_calls(tree: ast.AST):
    """Wywolania poza cialami funkcji i klas."""
    stack = [tree]
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        if isinstance(node, ast.Call):
            yield node
        stack.extend(ast.iter_child_nodes(node))


def supervised_fit_outside_folds(code: str) -> list[str]:
    """Opisy wywolan fit(X, y) na poziomie modulu poza sekcjami szablonu."""
    try:
        tree = ast.parse(code or "")
    except SyntaxError:
        return []
    template = _template_lines(code)
    found = []
    for call in _module_level_calls(tree):
        f = call.func
        if isinstance(f, ast.Attribute) and f.attr in FIT_METHODS:
            nazwa = f".{f.attr}()"
        elif (isinstance(f, ast.Name) and f.id in LABEL_SCORE_FUNCTIONS) or (
                isinstance(f, ast.Attribute) and f.attr in LABEL_SCORE_FUNCTIONS):
            nazwa = f"{getattr(f, 'id', None) or f.attr}()"
        else:
            continue
        if call.lineno in template:
            continue
        # tylko cale zmienne (fit(X, y)); X.iloc[tr] / X[tr] to wlasna petla po foldach -
        # strata czasu, ale nie przeciek
        etykiety = (call.args[1] if len(call.args) >= 2
                    else next((k.value for k in call.keywords if k.arg == "y"), None))
        dane = call.args[0] if call.args else None
        if isinstance(etykiety, ast.Name) and (dane is None or isinstance(dane, ast.Name)):
            found.append(f"linia {call.lineno}: {nazwa} z etykietami na pelnych danych")
    return sorted(found, key=lambda s: int(s.split()[1].rstrip(":")))


# Statystyki kolumn liczone na calym X: bez etykiet, ale z wierszami foldu testowego
# (przeciek transdukcyjny). Zmierzone w tescie odbiorczym qwen na mfeat-fourier (1.11.2026):
# 15 z 18 plikow, prog `X[col] > X[col].median()` i wybor kolumn po wariancji na calym X,
# dziedziczone przez kolejnych liderow. Wersja po wierszach (axis=1) nie miesza wierszy.
COLUMN_STATISTICS = {"mean", "median", "std", "var", "quantile", "nlargest", "nsmallest",
                     "rank", "value_counts", "describe", "corr", "cov", "qcut"}


def _row_wise(call: ast.Call) -> bool:
    for k in call.keywords:
        if k.arg == "axis" and isinstance(k.value, ast.Constant) and k.value.value in (1, "columns"):
            return True
    return False


def column_statistics_in_feature_engineering(code: str) -> list[str]:
    """Opisy statystyk kolumn na poziomie modulu w sekcji FEATURE_ENGINEERING."""
    try:
        tree = ast.parse(code or "")
    except SyntaxError:
        return []
    linie, inside = set(), False
    for nr, line in enumerate((code or "").splitlines(), 1):
        m = re.match(r"\s*#\s*===\s*FEATURE_ENGINEERING_(START|END)\s*===", line)
        if m:
            inside = m.group(1) == "START"
        elif inside:
            linie.add(nr)
    found = []
    for call in _module_level_calls(tree):
        f = call.func
        nazwa = f.attr if isinstance(f, ast.Attribute) else (f.id if isinstance(f, ast.Name) else "")
        if call.lineno in linie and nazwa in COLUMN_STATISTICS and not _row_wise(call):
            found.append(f"linia {call.lineno}: .{nazwa}() po wierszach calego zbioru")
    return sorted(set(found), key=lambda s: int(s.split()[1].rstrip(":")))
