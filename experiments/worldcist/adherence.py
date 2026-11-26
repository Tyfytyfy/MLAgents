"""Zgodność kodu z planem: deterministycznie (AST), bez LLM. Reguły zamrożone przed danymi.

Pola: skaler, kolumny do usunięcia, pierwszy zalecany algorytm. Liczy się WYWOŁANIE w kodzie, nie wzmianka
w komentarzu, stringu ani imporcie. Wartość nieokreślona daje None (nie 0 i nie 1).
"""

import ast
import io
import re
import tokenize

SCALERS = ("StandardScaler", "RobustScaler", "MinMaxScaler", "MaxAbsScaler", "PowerTransformer",
           "QuantileTransformer", "Normalizer")
SYNONYMS = (("StandardScaler", r"standard(?:\s*scal\w*|iz\w+|is\w+)|z-?score"), ("RobustScaler", r"robust\s*scal\w*"),
            ("MinMaxScaler", r"min\s*-?\s*max"), ("MaxAbsScaler", r"max\s*-?\s*abs"),
            ("PowerTransformer", r"power\s*transform\w*|yeo|box-?cox"), ("QuantileTransformer", r"quantile"))
CLASSES = ("HistGradientBoostingClassifier", "GradientBoostingClassifier", "RandomForestClassifier", "ExtraTreesClassifier",
           "XGBClassifier", "LGBMClassifier", "CatBoostClassifier", "LogisticRegressionCV", "LogisticRegression",
           "LinearSVC", "SVC", "KNeighborsClassifier", "DecisionTreeClassifier", "AdaBoostClassifier", "GaussianNB",
           "MLPClassifier", "LinearDiscriminantAnalysis", "QuadraticDiscriminantAnalysis", "RidgeClassifier",
           "SGDClassifier", "BaggingClassifier")
# kolejność ma znaczenie: szczegółowe przed ogólnymi (hist przed gradient boosting, linear svm przed svm)
SYNONYMS_ALGO = (("HistGradientBoostingClassifier", r"hist\w*\s*gradient"), ("XGBClassifier", r"xgb"),
                 ("LGBMClassifier", r"light\s*gbm|lgbm"), ("CatBoostClassifier", r"cat\s*boost"),
                 ("GradientBoostingClassifier", r"gradient\s*boost|\bgbm\b|\bgbdt\b"),
                 ("RandomForestClassifier", r"random\s*forest"), ("ExtraTreesClassifier", r"extra\s*trees|extremely\s*randomi"),
                 ("LogisticRegression", r"logistic"), ("LinearSVC", r"linear\s*sv[mc]"),
                 ("SVC", r"\bsv[mc]\b|support\s*vector"), ("KNeighborsClassifier", r"\bk-?nn\b|nearest\s*neighbo"),
                 ("DecisionTreeClassifier", r"decision\s*tree"), ("AdaBoostClassifier", r"ada\s*boost"),
                 ("GaussianNB", r"naive\s*bayes|\bnb\b"), ("MLPClassifier", r"\bmlp\b|perceptron|neural\s*net"),
                 ("LinearDiscriminantAnalysis", r"\blda\b|linear\s*discriminant"), ("RidgeClassifier", r"\bridge\b"))


def plan_scaler(text) -> str | None:
    """Skaler z planu; „brak skalowania” to 'NONE'; dwa różne skalery albo nieznana nazwa to None."""
    t = str(text or "").strip()
    if not t:
        return None
    if re.match(r"(?i)(none|no\b|not\b|n/?a\b|brak)", t):
        return "NONE"
    exact = {s for s in SCALERS if s in t}
    found = exact or {name for name, rx in SYNONYMS if re.search(rx, t, re.I)}
    return next(iter(found)) if len(found) == 1 else None


def plan_algorithm(name) -> str | None:
    """Klasa sklearn/xgboost z nazwy algorytmu w planie: najpierw dokładna nazwa klasy (także w nawiasie), potem opis."""
    t = str(name or "")
    exact = [c for c in CLASSES if re.search(rf"\b{c}\b", t)]
    if exact:
        return exact[0]
    return next((cls for cls, rx in SYNONYMS_ALGO if re.search(rx, t, re.I)), None)


def calls(code: str) -> set[str] | None:
    """Nazwy wywołane w kodzie; None, gdy kodu nie ma. Składniowo zepsuty kod: tokeny bez komentarzy i stringów."""
    if not (code or "").strip():
        return None
    try:
        tree = ast.parse(code)
        return {n.func.id if isinstance(n.func, ast.Name) else n.func.attr for n in ast.walk(tree)
                if isinstance(n, ast.Call) and isinstance(n.func, (ast.Name, ast.Attribute))}
    except (SyntaxError, ValueError):
        pass
    out, prev = set(), None
    try:
        for tok in tokenize.generate_tokens(io.StringIO(code).readline):
            if tok.type == tokenize.OP and tok.string == "(" and prev:
                out.add(prev)
            prev = tok.string if tok.type == tokenize.NAME else None
    except (tokenize.TokenError, IndentationError, SyntaxError):
        pass
    return out


def dropped(code: str) -> set[str] | None:
    """Nazwy kolumn (stałe tekstowe) podane w wywołaniu .drop(...) albo w zmiennej użytej w .drop(...).
    None, gdy kodu nie da się sparsować."""
    try:
        tree = ast.parse(code or "")
    except (SyntaxError, ValueError):
        return None
    strings = lambda node: {n.value for n in ast.walk(node) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    assigned = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, ast.Name):
                    assigned.setdefault(t.id, set()).update(strings(n.value))
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "drop":
            for a in list(n.args) + [k.value for k in n.keywords if k.arg in (None, "columns", "labels")]:
                out |= strings(a)
                for v in ast.walk(a):
                    if isinstance(v, ast.Name):
                        out |= assigned.get(v.id, set())
    return out


def adherence(plan: dict, code: str, columns: list[str], algorithms=(), target: str | None = None) -> dict:
    """Wartości True/False/None dla pól scaler_ok, drop_ok, algo_ok."""
    used = calls(code)
    if used is None:
        return {"scaler_ok": None, "drop_ok": None, "algo_ok": None}
    asked = plan_scaler(plan.get("scaling_method"))
    in_code = {s for s in SCALERS if s in used}
    scaler = None if asked is None else (not in_code if asked == "NONE" else asked in in_code)
    raw = plan.get("features_to_drop")
    drop = {c for c in raw if isinstance(c, str) and c in columns and c != target} if isinstance(raw, list) else set()
    gone = dropped(code)
    algo = plan_algorithm(algorithms[0]) if algorithms else None
    return {"scaler_ok": scaler, "drop_ok": None if not drop or gone is None else drop <= gone,
            "algo_ok": None if algo is None else algo in used}
