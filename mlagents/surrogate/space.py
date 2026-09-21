"""Przestrzeń poszukiwań: rdzeń stały plus rozszerzenia proponowane przez LLM.

Rdzeń odpowiada dokładnie siatce zmierzonej w analysis/action_space_signal.py
(5 skalowań x 4 selekcje x 4 przepróbkowania x 6 modeli = 480 specyfikacji), więc
wyniki modelu zastępczego są bezpośrednio porównywalne z tamtymi pomiarami.

LLM może przestrzeń ROZSZERZAĆ, ale nie zawężać. Powód jest zmierzony: na
`mfeat-morphological` heurystyczna rekomendacja pominęła LogisticRegression, która
na tym zbiorze jest najlepsza (0,7440 wobec 0,7190 dla SVC). Gdyby prior modelu
decydował o kształcie przestrzeni, las nigdy by tej opcji nie zobaczył.
"""

FIELDS = ("scaler", "selector", "sampler", "model", "decision")

CORE_SPACE: dict[str, list[str | None]] = {
    "scaler": [
        None,
        "sklearn.preprocessing.StandardScaler",
        "sklearn.preprocessing.MinMaxScaler",
        "sklearn.preprocessing.RobustScaler",
        "sklearn.preprocessing.PowerTransformer",
    ],
    "selector": [
        None,
        "sklearn.feature_selection.VarianceThreshold",
        "sklearn.feature_selection.SelectKBest",
        "sklearn.decomposition.PCA",
    ],
    "sampler": [
        None,
        "imblearn.over_sampling.SMOTE",
        "imblearn.under_sampling.RandomUnderSampler",
        "class_weight",                     # nie krok pipeline'u, tylko parametr modelu
    ],
    "model": [
        "sklearn.linear_model.LogisticRegression",
        "sklearn.svm.SVC",
        "sklearn.neighbors.KNeighborsClassifier",
        "sklearn.ensemble.RandomForestClassifier",
        "sklearn.ensemble.ExtraTreesClassifier",
        "sklearn.ensemble.HistGradientBoostingClassifier",
    ],
    # Regula decyzyjna owijajaca caly pipeline (progi/priory klas). Rdzen: brak.
    # Wartosci pochodza wylacznie z rejestru komponentow (mlagents/components).
    "decision": [None],
}

# Nie kazdy model wspiera class_weight. Listy nie da sie utrzymac recznie, bo komponenty
# moga pochodzic z propozycji modelu jezykowego — sprawdzamy wiec sygnature konstruktora.
# Wynik jest zapamietywany, bo `enumerate_specs` pyta o to setki razy.
_CLASS_WEIGHT_CACHE: dict[str, bool] = {}


def supports_class_weight(path: str) -> bool:
    if path in _CLASS_WEIGHT_CACHE:
        return _CLASS_WEIGHT_CACHE[path]
    ok = False
    try:
        import importlib
        import inspect
        from mlagents.components.registry import get as get_component, is_component
        if is_component(path):
            obj = get_component(path).load_class()
        else:
            module, _, cls = path.rpartition(".")
            obj = getattr(importlib.import_module(module), cls)
        ok = "class_weight" in inspect.signature(obj.__init__).parameters
    except Exception:
        ok = False
    _CLASS_WEIGHT_CACHE[path] = ok
    return ok


def build_space(extensions: dict[str, list[str]] | None = None,
                prune: dict[str, list[str]] | None = None) -> dict[str, list]:
    """Rdzeń + propozycje LLM-a. `prune` usuwa wyłącznie wartości SPOZA rdzenia."""
    space = {f: list(CORE_SPACE[f]) for f in FIELDS}
    for field, values in (extensions or {}).items():
        if field not in space:
            continue
        for v in values:
            if v and v not in space[field]:
                space[field].append(v)
    for field, values in (prune or {}).items():
        for v in values:
            if v in space.get(field, []) and v not in CORE_SPACE[field]:
                space[field].remove(v)
    return space


def enumerate_specs(space: dict[str, list]) -> list[dict]:
    """Wszystkie wykonalne kombinacje. Niewykonalne pary są pomijane, nie karane."""
    import itertools
    out = []
    for combo in itertools.product(*(space[f] for f in FIELDS)):
        spec = dict(zip(FIELDS, combo))
        if spec["sampler"] == "class_weight" and not supports_class_weight(spec["model"]):
            continue
        out.append(spec)
    return out


def spec_key(spec: dict) -> tuple:
    return tuple(spec.get(f) for f in FIELDS)
