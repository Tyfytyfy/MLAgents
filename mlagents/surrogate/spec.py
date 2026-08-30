"""Specyfikacja pipeline'u: walidacja i renderowanie do kodu.

LLM nie pisze kodu pipeline'u — podaje specyfikację, a ten moduł ją renderuje.
Dzięki temu miejsce przepróbkowania, kolejność kroków i protokół walidacji nie są
przedmiotem generacji, tylko szablonu. Zmierzone na starym systemie: 27,9% plików
miało wyciek przez przepróbkowanie przed podziałem, a 63% niezgodny protokół.

Kontrakt z mlagents/codegen/evaluation_template.py: wyrenderowany kod definiuje
`model` jako NIEWYTRENOWANY Pipeline, resztę dokłada szablon.
"""

from mlagents.surrogate.space import FIELDS, supports_class_weight

# Domyślne argumenty, bez których krok nie ma sensu albo nie jest powtarzalny.
DEFAULT_PARAMS = {
    "sklearn.feature_selection.SelectKBest": {"k": "min(20, X.shape[1])"},
    "sklearn.decomposition.PCA": {"n_components": "min(20, X.shape[1])", "random_state": 42},
    "imblearn.over_sampling.SMOTE": {"random_state": 42, "k_neighbors": 3},
    "imblearn.under_sampling.RandomUnderSampler": {"random_state": 42},
    "sklearn.linear_model.LogisticRegression": {"max_iter": 1000, "random_state": 42},
    "sklearn.svm.SVC": {"probability": True, "random_state": 42},
    "sklearn.ensemble.RandomForestClassifier": {"n_estimators": 100, "random_state": 42, "n_jobs": -1},
    "sklearn.ensemble.ExtraTreesClassifier": {"n_estimators": 100, "random_state": 42, "n_jobs": -1},
    "sklearn.ensemble.HistGradientBoostingClassifier": {"random_state": 42},
    "xgboost.XGBClassifier": {"random_state": 42, "n_jobs": -1, "verbosity": 0},
    "lightgbm.LGBMClassifier": {"random_state": 42, "n_jobs": -1, "verbose": -1},
    "catboost.CatBoostClassifier": {"random_state": 42, "verbose": 0},
    "sklearn.neural_network.MLPClassifier": {"random_state": 42, "max_iter": 500},
    "sklearn.preprocessing.QuantileTransformer": {"random_state": 42, "n_quantiles": "min(1000, X.shape[0])"},
    "sklearn.feature_selection.SelectFromModel": {"estimator": "ExtraTreesClassifier(n_estimators=50, random_state=42)"},
    "imblearn.over_sampling.BorderlineSMOTE": {"random_state": 42, "k_neighbors": 3},
    "imblearn.combine.SMOTETomek": {"random_state": 42},
    "imblearn.combine.SMOTEENN": {"random_state": 42},
    "imblearn.over_sampling.ADASYN": {"random_state": 42, "n_neighbors": 3},
    "imblearn.over_sampling.SVMSMOTE": {"random_state": 42, "k_neighbors": 3},
    "sklearn.feature_selection.SelectPercentile": {"percentile": 50},
    "sklearn.tree.DecisionTreeClassifier": {"random_state": 42},
    "sklearn.preprocessing.Normalizer": {},
}
RAW_VALUES = ("min(", "X.shape", "ExtraTreesClassifier(")

# Wartosci parametrow moga same odwolywac sie do klas — np. SelectFromModel dostaje
# estymator. Renderer musi wtedy dolozyc import, inaczej kod pada na NameError.
PARAM_IMPORTS = {
    "ExtraTreesClassifier(": "from sklearn.ensemble import ExtraTreesClassifier",
    "RandomForestClassifier(": "from sklearn.ensemble import RandomForestClassifier",
    "LogisticRegression(": "from sklearn.linear_model import LogisticRegression",
}          # wyrażenia wstawiane bez cudzysłowów


def _short(path: str) -> str:
    return path.rsplit(".", 1)[-1]


def _render_params(params: dict) -> str:
    out = []
    for k, v in (params or {}).items():
        if isinstance(v, str) and any(v.startswith(p) or p in v for p in RAW_VALUES):
            out.append(f"{k}={v}")
        elif isinstance(v, str):
            out.append(f"{k}={v!r}")
        else:
            out.append(f"{k}={v}")
    return ", ".join(out)


def validate(spec: dict, space: dict) -> list[str]:
    """Lista problemów. Pusta = specyfikacja wykonalna."""
    problems = []
    for f in FIELDS:
        if f not in spec:
            problems.append(f"brak pola '{f}'")
        elif spec[f] is not None and spec[f] not in space.get(f, []):
            problems.append(f"pole '{f}': wartość '{spec[f]}' spoza przestrzeni")
    if spec.get("model") is None:
        problems.append("pole 'model' nie może być puste")
    if spec.get("sampler") == "class_weight" and not supports_class_weight(spec.get("model") or ""):
        problems.append(f"{_short(spec['model'])} nie wspiera class_weight")
    return problems


def render(spec: dict, target_column: str, params: dict | None = None) -> str:
    """Specyfikacja -> kod z sekcjami, które uzupełni evaluation_template."""
    params = params or {}
    imports = {"import pandas as pd", "import numpy as np",
               "from sklearn.preprocessing import LabelEncoder",
               "from imblearn.pipeline import Pipeline as ImbPipeline"}
    steps, extra = [], {}

    for field in ("scaler", "selector", "sampler"):
        path = spec.get(field)
        if not path or path == "class_weight":
            continue
        module, cls = path.rsplit(".", 1)
        imports.add(f"from {module} import {cls}")
        p = {**DEFAULT_PARAMS.get(path, {}), **params.get(field, {})}
        rendered = _render_params(p)
        for wzorzec, imp in PARAM_IMPORTS.items():
            if wzorzec in rendered:
                imports.add(imp)
        steps.append(f"    ('{field}', {cls}({rendered})),")

    if spec.get("sampler") == "class_weight":
        extra["class_weight"] = "balanced"

    model_path = spec["model"]
    module, cls = model_path.rsplit(".", 1)
    imports.add(f"from {module} import {cls}")
    mp = {**DEFAULT_PARAMS.get(model_path, {}), **extra, **params.get("model", {})}
    rendered = _render_params(mp)
    for wzorzec, imp in PARAM_IMPORTS.items():
        if wzorzec in rendered:
            imports.add(imp)
    steps.append(f"    ('classifier', {cls}({rendered})),")

    imports_block = "\n".join(sorted(imports))
    steps_block = "\n".join(steps)
    return f"""# === IMPORTS_START ===
{imports_block}
RANDOM_SEED = 42
# === IMPORTS_END ===

# === DATA_LOADING_START ===
data = pd.read_csv('data.csv')
data = data.dropna(subset=['{target_column}'])
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
X = data.drop(columns=['{target_column}'])
y = data['{target_column}']
for col in X.select_dtypes(include=['object', 'category', 'bool']).columns:
    X[col] = LabelEncoder().fit_transform(X[col].astype(str))
X = X.apply(pd.to_numeric, errors='coerce')
X = X.fillna(X.median(numeric_only=True)).fillna(0)
# Etykiety kodowane ZAWSZE do 0..n-1, nie tylko gdy sa tekstowe. XGBoost odrzuca
# etykiety spoza tego zakresu ("Invalid classes inferred from unique values of y:
# Expected [0 1 2], got [1 2 3]") - a cmc ma klasy 1,2,3 jako liczby calkowite.
# Kodowanie jest odwracalne i nie zmienia zadnej metryki.
y = pd.Series(LabelEncoder().fit_transform(y.astype(str)), index=y.index)
# === FEATURE_ENGINEERING_END ===

# === DATA_SPLITTING_START ===
pass
# === DATA_SPLITTING_END ===

# === ALGORITHM_SELECTION_START ===
model = ImbPipeline(steps=[
{steps_block}
])
# === ALGORITHM_SELECTION_END ===

# === MODEL_TRAINING_START ===
pass
# === MODEL_TRAINING_END ===

# === PREDICTION_START ===
pass
# === PREDICTION_END ===
"""
