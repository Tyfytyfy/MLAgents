"""Kontrola wycieku przez analizę drzewa składni — zamiast dopasowywania tekstu.

Detektor tekstowy w static_check.py szuka nazwy klasy z `imblearn` i wywołania
`.fit_resample(` położonego PRZED podziałem. Trzy rzeczy przechodzą obok niego:

    from imblearn.over_sampling import SMOTE as S    # alias — wzorzec nie zna nazwy
    X, y = S().fit_resample(X, y)

    def przygotuj(X, y):                             # opakowanie w funkcję —
        return SMOTE().fit_resample(X, y)            # pozycja w pliku myli heurystykę

    for tr, te in cv.split(X, y):                    # przepróbkowanie WEWNĄTRZ foldu
        Xr, yr = SMOTE().fit_resample(X[tr], y[tr])  # poprawne, a tekstowo podejrzane

Analiza drzewa rozstrzyga to inaczej: rozwiązuje aliasy importów, znajduje wywołania
`fit_resample` niezależnie od nazwy zmiennej i sprawdza, czy wynik trafia do danych,
po których później następuje podział — oraz czy wywołanie nie stoi wewnątrz pętli
po foldach, gdzie jest poprawne.

Motywacja pomiarowa: raportujemy "6 prób wycieku odrzuconych, 0 wykonanych", ale to
liczba WYKRYTYCH, nie wszystkich. Jeśli detektor tekstowy ma fałszywe negatywy, nasze
własne liczby są zawyżone — dokładnie tak jak wyniki, które korygowaliśmy w pracy mgr.
"""

import ast

RESAMPLER_MODULES = ("imblearn",)
RESAMPLER_NAMES = {"SMOTE", "SMOTENC", "SMOTEN", "BorderlineSMOTE", "SVMSMOTE", "KMeansSMOTE",
                   "ADASYN", "RandomOverSampler", "RandomUnderSampler", "TomekLinks",
                   "NearMiss", "EditedNearestNeighbours", "ClusterCentroids", "SMOTETomek",
                   "SMOTEENN", "CondensedNearestNeighbour", "AllKNN"}
SPLIT_METHODS = {"split"}
SPLIT_FUNCS = {"train_test_split"}


class _Analyzer(ast.NodeVisitor):
    def __init__(self):
        self.resampler_aliases: set[str] = set()      # lokalne nazwy klas przepróbkowujących
        self.resampler_vars: set[str] = set()         # zmienne trzymające instancję
        self.pipeline_steps: set[str] = set()         # przepróbkowanie użyte jako krok pipeline'u
        self.resample_calls: list[dict] = []          # wywołania fit_resample
        self.split_inputs: set[str] = set()           # nazwy podawane do split/train_test_split
        self.resample_outputs: set[str] = set()       # zmienne otrzymane z fit_resample
        self._loop_over_split = 0

    # --- importy: rozwiązanie aliasów ---
    def visit_ImportFrom(self, node):
        mod = node.module or ""
        if mod.split(".")[0] in RESAMPLER_MODULES:
            for a in node.names:
                if a.name in RESAMPLER_NAMES:
                    self.resampler_aliases.add(a.asname or a.name)
        self.generic_visit(node)

    def visit_Import(self, node):
        self.generic_visit(node)

    # --- przypisania: zmienna trzymająca instancję oraz WYJŚCIE przepróbkowania ---
    def visit_Assign(self, node):
        if isinstance(node.value, ast.Call):
            fname = _call_name(node.value)
            if fname in self.resampler_aliases or fname in RESAMPLER_NAMES:
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        self.resampler_vars.add(t.id)
            # X_res, y_res = sampler.fit_resample(X, y) — wynik trzeba sledzic dalej,
            # bo podzial czesto dostaje dane pod NOWA nazwa. Bez tego umykal wzorzec
            # "przeprobkuj calosc, potem podziel wynik" (zmierzone: 13 plikow).
            _val = node.value
            if isinstance(_val, ast.Subscript):
                _val = _val.value
            if _call_attr(_val) == "fit_resample":
                for tgt in node.targets:
                    for n in ast.walk(tgt):
                        if isinstance(n, ast.Name):
                            self.resample_outputs.add(n.id)
        self.generic_visit(node)

    # --- petle po foldach: przeprobkowanie w srodku jest poprawne ---
    def visit_For(self, node):
        over_split = any(isinstance(n, ast.Call) and _call_attr(n) in SPLIT_METHODS
                         for n in ast.walk(node.iter))
        self._loop_over_split += int(over_split)
        self.generic_visit(node)
        self._loop_over_split -= int(over_split)

    def visit_Call(self, node):
        attr = _call_attr(node)
        fname = _call_name(node)

        if attr == "fit_resample":
            owner = node.func.value if isinstance(node.func, ast.Attribute) else None
            owner_name = owner.id if isinstance(owner, ast.Name) else _call_name(owner) if owner else None
            # Metoda `fit_resample` wystepuje wylacznie na obiektach imblearn -
            # samplerach i pipeline'ach je zawierajacych. Wlasciciel nie ma znaczenia:
            # `pipeline.fit_resample(X, y)` przeprobkowuje caly zbior tak samo jak
            # `smote.fit_resample(X, y)`. Poprzednia wersja wymagala rozpoznania nazwy
            # i przez to przepuszczala wywolania na zmiennej `pipeline`.
            is_resampler = True
            self.resample_calls.append({
                "line": node.lineno,
                "args": [a.id for a in node.args if isinstance(a, ast.Name)],
                "inside_fold_loop": self._loop_over_split > 0,
                "resampler": bool(is_resampler),
                "owner": owner_name,
            })

        if attr in SPLIT_METHODS or fname in SPLIT_FUNCS:
            for a in node.args:
                if isinstance(a, ast.Name):
                    self.split_inputs.add(a.id)

        # przeprobkowanie jako krok pipeline'u: ('sampler', SMOTE())
        if fname in ("Pipeline", "ImbPipeline", "make_pipeline"):
            for n in ast.walk(node):
                if isinstance(n, ast.Call) and _call_name(n) in (self.resampler_aliases | RESAMPLER_NAMES):
                    self.pipeline_steps.add(_call_name(n))

        self.generic_visit(node)


def _call_name(node) -> str | None:
    if not isinstance(node, ast.Call):
        return None
    f = node.func
    if isinstance(f, ast.Name):
        return f.id
    if isinstance(f, ast.Attribute):
        return f.attr
    return None


def _call_attr(node) -> str | None:
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        return node.func.attr
    return None


def resampling_leakage_ast(code: str) -> str | None:
    """Czy przepróbkowanie działa na danych, które później są dzielone.

    Zwraca opis problemu albo None. Nie rzuca wyjątków — kod niekompilujący się
    jest sprawą kontroli składni, nie tej.
    """
    try:
        tree = ast.parse(code or "")
    except Exception:
        return None

    a = _Analyzer()
    a.visit(tree)

    # Wynik przeprobkowania podany do podzialu - ten sam wyciek, tylko pod nowa nazwa.
    przez_wynik = a.resample_outputs & a.split_inputs
    if przez_wynik and not all(c["inside_fold_loop"] for c in a.resample_calls):
        return (f"wynik fit_resample ({sorted(przez_wynik)}) jest pozniej dzielony — "
                f"przeprobkowanie objelo caly zbior przed podzialem")

    for call in a.resample_calls:
        if call["inside_fold_loop"]:
            continue                       # przepróbkowanie wewnątrz foldu — poprawne
        if not call["resampler"]:
            continue
        touched = set(call["args"])
        shared = touched & a.split_inputs
        if shared:
            return (f"linia {call['line']}: fit_resample() na {sorted(shared)}, "
                    f"a te same dane są później dzielone — przepróbkowanie widzi fold testowy")
        if touched and not a.split_inputs:
            return (f"linia {call['line']}: fit_resample() na {sorted(touched)} poza pętlą "
                    f"walidacji — przepróbkowanie obejmuje cały zbiór")
    return None


def summary(code: str) -> dict:
    """Diagnostyka do porównania z detektorem tekstowym."""
    try:
        tree = ast.parse(code or "")
    except Exception as exc:
        return {"parse_error": f"{type(exc).__name__}: {exc}"}
    a = _Analyzer()
    a.visit(tree)
    return {"aliases": sorted(a.resampler_aliases), "vars": sorted(a.resampler_vars),
            "resample_outputs": sorted(a.resample_outputs),
            "pipeline_steps": sorted(a.pipeline_steps),
            "resample_calls": a.resample_calls, "split_inputs": sorted(a.split_inputs),
            "verdict": resampling_leakage_ast(code)}
