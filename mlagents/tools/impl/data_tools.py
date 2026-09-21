"""Narzędzia do oglądania danych i tworzenia cech pochodnych.

`add_feature` jest jedynym narzędziem, które odblokowuje niezmierzoną dotąd rolę modelu
językowego: cechę wyprowadzoną ze ZNACZENIA kolumn. Stała lista komponentów odtworzy
XGBoost albo SMOTE; nie odtworzy `credit_amount / duration`, bo to zależy od tego, co
kolumny znaczą na tym konkretnym zbiorze. AutoGluon i TabPFN widzą typy, nie znaczenie.

`inspect_column` daje modelowi podstawę do takiej decyzji — rozkład, relację z celem,
wartości w podziale na klasy — na żądanie, zamiast stałego pakietu w prompcie.

Obie działają na danych, nie na wyobrażeniu o danych: wyrażenie jest liczone na
prawdziwej ramce, zanim trafi do kodu, i odrzucane, gdy daje same braki albo stałą.
"""

import ast
import re

import numpy as np
import pandas as pd

from mlagents.tools.registry import Tool, register

MAX_ROWS = 5000
FEATURE_SECTION = "FEATURE_ENGINEERING"

# Nazwy dozwolone w wyrazeniu cechy. Wyrazenie liczy sie na ramce X, wiec potrzebne sa
# tylko operacje wektorowe - bez importow, bez wywolan systemowych, bez atrybutow spoza tej listy.
ALLOWED_CALLS = {"abs", "log", "log1p", "sqrt", "exp", "minimum", "maximum", "where",
                 "clip", "round", "sign", "square", "int", "float", "bool"}
ALLOWED_ATTRS = {"fillna", "abs", "clip", "round", "astype", "rank", "diff", "sum", "mean",
                 "std", "min", "max", "replace", "map", "isna", "notna"}


def _frame(state) -> tuple[pd.DataFrame, pd.Series | None]:
    df = pd.read_csv(state["data_file_path"])
    target = (state.get("target_analysis") or {}).get("target_variable")
    col = target if (target and target in df.columns) else df.columns[-1]
    if len(df) > MAX_ROWS:
        df = df.sample(MAX_ROWS, random_state=0)
    return df.drop(columns=[col]), df[col]


def _mutual_info(values: pd.Series, y: pd.Series) -> float | None:
    from sklearn.feature_selection import mutual_info_classif
    from sklearn.preprocessing import LabelEncoder
    v = pd.to_numeric(values, errors="coerce")
    if v.isna().all() or v.nunique() < 2:
        return None
    yy = LabelEncoder().fit_transform(y.astype(str))
    return float(mutual_info_classif(v.fillna(v.median()).to_frame(), yy, random_state=0)[0])


def _check_expression(expr: str, columns: list[str]) -> str | None:
    """Czy wyrazenie jest wektorowe i odwoluje sie wylacznie do istniejacych kolumn."""
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        return f"blad skladni: {exc.msg}"
    used = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
            used.add(str(node.slice.value))
        elif isinstance(node, ast.Attribute) and node.attr not in ALLOWED_ATTRS:
            if not (isinstance(node.value, ast.Name) and node.value.id == "np"):
                return f"niedozwolony atrybut '.{node.attr}'"
        elif isinstance(node, ast.Call):
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)
            if name and name not in ALLOWED_CALLS and name not in ALLOWED_ATTRS:
                return f"niedozwolone wywolanie '{name}()'"
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            return "importy sa niedozwolone w wyrazeniu cechy"
    nieznane = [c for c in used if c not in columns]
    if nieznane:
        return f"nieistniejace kolumny: {nieznane}"
    return None


def inspect_column(state, name: str) -> str:
    X, y = _frame(state)
    if name not in X.columns:
        bliskie = [c for c in X.columns if name.lower() in c.lower()][:5]
        return (f"brak kolumny '{name}'. Dostepne ({len(X.columns)}): "
                f"{', '.join(map(str, X.columns[:15]))}"
                + (f"\npodobne: {bliskie}" if bliskie else ""))
    col = X[name]
    out = [f"kolumna {name}  typ={col.dtype}  unikalnych={col.nunique()}  "
           f"brakow={col.isna().sum()}"]
    num = pd.to_numeric(col, errors="coerce")
    if num.notna().sum() > 0:
        q = num.quantile([0, .25, .5, .75, 1]).round(4).tolist()
        out.append(f"  kwantyle 0/25/50/75/100: {q}   skosnosc {num.skew():.2f}")
        odst = ((num < q[1] - 1.5 * (q[3] - q[1])) | (num > q[3] + 1.5 * (q[3] - q[1]))).sum()
        out.append(f"  wartosci odstajace: {odst} ({100 * odst / len(num):.1f}%)")
    mi = _mutual_info(col, y)
    if mi is not None:
        out.append(f"  informacja wzajemna z celem: {mi:.4f}")
    if num.notna().sum() > 0 and y.nunique() <= 12:
        sr = num.groupby(y).mean().round(3)
        out.append("  srednia w podziale na klasy: " +
                   ", ".join(f"{k}={v}" for k, v in sr.items()))
    return "\n".join(out)


def add_feature(state, name: str, expression: str) -> str:
    """Dodaje ceche pochodna. Wyrazenie operuje na ramce X, np. X['a'] / X['b']."""
    if not re.fullmatch(r"[A-Za-z_]\w{0,40}", name or ""):
        return "nazwa cechy musi byc poprawnym identyfikatorem Pythona"
    X, y = _frame(state)
    problem = _check_expression(expression, list(map(str, X.columns)))
    if problem:
        return f"ODRZUCONE: {problem}"

    try:
        values = eval(expression, {"__builtins__": {}, "np": np, "pd": pd,
                                   "int": int, "float": float, "bool": bool}, {"X": X})   # noqa: S307
    except Exception as exc:
        return f"ODRZUCONE: wyrazenie nie liczy sie na danych - {type(exc).__name__}: {exc}"
    values = pd.Series(values, index=X.index) if not isinstance(values, pd.Series) else values
    num = pd.to_numeric(values, errors="coerce")
    if num.isna().mean() > 0.5:
        return f"ODRZUCONE: {100 * num.isna().mean():.0f}% wartosci to braki"
    if num.nunique() < 2:
        return "ODRZUCONE: cecha jest stala, nie niesie informacji"

    mi = _mutual_info(values, y)
    najlepsza = max((_mutual_info(X[c], y) or 0) for c in X.columns)
    ocena = (f"informacja wzajemna {mi:.4f}" if mi is not None else "informacja wzajemna: n/d")
    if mi is not None and najlepsza > 0:
        ocena += f" (najlepsza istniejaca cecha: {najlepsza:.4f})"

    # wstawienie do kodu roboczego, na koncu sekcji inzynierii cech
    from mlagents.tools.impl.code_tools import _section_re, _current
    code = _current(state)
    m = _section_re(FEATURE_SECTION).search(code)
    if not m:
        return f"brak sekcji {FEATURE_SECTION} w kodzie roboczym"
    linia = f"X['{name}'] = {expression}\n"
    if linia in m.group(2):
        return f"cecha {name} jest juz w kodzie"
    updated = _section_re(FEATURE_SECTION).sub(
        lambda mm: mm.group(1) + mm.group(2) + linia + mm.group(3), code, count=1)
    try:
        compile(updated, "<working>", "exec")
    except SyntaxError as exc:
        return f"ODRZUCONE: po wstawieniu kod nie kompiluje sie - {exc.msg}"
    state["working_code"] = updated
    state.setdefault("added_features", []).append({"name": name, "expr": expression, "mi": mi})
    return (f"OK: cecha {name} = {expression} dodana do {FEATURE_SECTION}. {ocena}. "
            f"Uruchom quick_eval, zeby sprawdzic, czy poprawia wynik.")


def list_tried(state) -> str:
    log = [e for e in (state.get("trial_log") or []) if e.get("accuracy") is not None]
    if not log:
        return "(brak wypróbowanych konfiguracji w tym przebiegu)"
    lines = ["wypróbowane w tym przebiegu (od najlepszej):"]
    for e in sorted(log, key=lambda x: -x["accuracy"])[:12]:
        czyt = ", ".join(v for part in (e.get("fingerprint") or "").split("|")
                         for k, _, v in [part.partition(":")] if v and k != "hp")
        std = f"  rozrzut {e['fold_std']:.3f}" if e.get("fold_std") else ""
        lines.append(f"  {e['accuracy']:.4f}  {czyt}{std}")
    dodane = state.get("added_features") or []
    if dodane:
        lines.append("dodane cechy: " + ", ".join(d["name"] for d in dodane))
    return "\n".join(lines)


register(Tool("inspect_column", "Rozkład kolumny, informacja wzajemna z celem, wartości odstające "
              "i średnia w podziale na klasy. Używaj, zanim zdecydujesz, co z kolumną zrobić.",
              {"name": {"type": "string", "description": "nazwa kolumny"}},
              inspect_column, required=["name"]))
register(Tool("add_feature", "Dodaje cechę pochodną z wyrażenia na ramce X, np. "
              "\"X['credit_amount'] / X['duration']\". Wyrażenie jest liczone na prawdziwych danych "
              "i odrzucane, gdy się nie liczy, jest stałe albo daje same braki. Zwraca informację "
              "wzajemną nowej cechy na tle najlepszej istniejącej.",
              {"name": {"type": "string", "description": "nazwa nowej kolumny"},
               "expression": {"type": "string", "description": "wyrażenie na X, np. X['a'] / X['b']"}},
              add_feature, required=["name", "expression"]))
register(Tool("list_tried", "Konfiguracje wypróbowane w tym przebiegu z wynikami i rozrzutem foldów.",
              {}, list_tried))
