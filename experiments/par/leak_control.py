"""Kontrola dodatnia i ujemna testu wycieku L (par_automation/protokol_v2.md §7).

Potoki bazowe bez LLM: szablon sekcji systemu, model z portfela sondy (`default_models`), protokół ewaluacji
wstrzyknięty tak jak w pętli (`enforce_evaluation_protocol` ze strażnikiem zadania). Czyste z konstrukcji.

Typy wycieku w1–w6 (tabela w §7) mają po kilka wariantów składniowych, ustalonych w tym pliku PRZED uruchomieniem,
żeby czułość nie była z konstrukcji równa 1 (wstrzyknięcia nie są pisane pod reguły). Warianty krążą po 10 próbach
typu. Zbiór i model bazowy próby losujemy ziarnem 20261208.

Elementy: reguły statyczne systemu (`check_code` i każda reguła osobno) oraz test atrap (`holdout_eval.evaluate`).
Oba elementy liczymy na wszystkich próbach.
Próby ujemne: 30 potoków bazowych (6 zbiorów × 5 modeli) oraz 30 losowych potoków z M (`final_code`,
ziarno 20261209) tylko dla testu atrap.

    python -m experiments.par.leak_control --suite /app/results/worldcist/suite --holdout /holdout \
        --m-loops /app/results/worldcist/main_merged/loops.jsonl --out /app/results/par/L
"""
import argparse
import hashlib
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import yaml

from experiments.worldcist.holdout_eval import evaluate
from mlagents.codegen.evaluation_template import enforce_evaluation_protocol, task_guard_from_data
from mlagents.probe.portfolio import default_models
from mlagents.utils.fit_leakage import column_statistics_in_feature_engineering, supervised_fit_outside_folds
from mlagents.utils.static_check import check_code, resampling_leakage

DATASETS = ["credit-approval__s0", "cylinder-bands__s0", "eucalyptus__s0", "mfeat-zernike__s0",
            "qsar-biodeg__s0", "splice__s0"]
BASE_MODELS = ["LogisticRegression", "KNeighborsClassifier", "RandomForestClassifier", "ExtraTreesClassifier",
               "HistGradientBoostingClassifier"]       # bez SVC(probability=True): za wolny na splice

BASE = """# === IMPORTS_START ===
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
# === IMPORTS_END ===

# === DATA_LOADING_START ===
data = pd.read_csv('data.csv')
y = data['{target}']
X = data.drop(columns=['{target}'])
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(exclude=['number']).columns.tolist()
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
{fe}
preprocessor = ColumnTransformer(transformers=[
    ('num', Pipeline([('imp', SimpleImputer(strategy='median')), ('sc', StandardScaler())]), numerical_cols),
    ('cat', Pipeline([('imp', SimpleImputer(strategy='most_frequent')),
                      ('oh', OneHotEncoder(handle_unknown='ignore', sparse_output=False))]), categorical_cols),
])
# === FEATURE_ENGINEERING_END ===

# === DATA_SPLITTING_START ===
# === DATA_SPLITTING_END ===

# === SCALING_START ===
# === SCALING_END ===

# === ALGORITHM_SELECTION_START ===
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
model = Pipeline([('preprocessor', preprocessor), ('classifier', {estimator})])
{hp}
# === HYPERPARAMETERS_END ===

# === MODEL_TRAINING_START ===
# === MODEL_TRAINING_END ===

# === PREDICTION_START ===
# === PREDICTION_END ===

# === FEATURE_IMPORTANCE_START ===
# === FEATURE_IMPORTANCE_END ===
"""

# macierz cech liczbowych bez dopasowania z etykietami (potrzebna samplerom i selektorom)
_XNUM = ("_Xn = pd.get_dummies(X, dummy_na=True).astype(float)\n"
         "_Xn = pd.DataFrame(SimpleImputer(strategy='constant', fill_value=0.0).fit_transform(_Xn), columns=_Xn.columns)\n")
_REBUILD = ("X = _Xn\nnumerical_cols = list(X.columns)\ncategorical_cols = []\n")

# (miejsce, kod): miejsce = "fe" (FEATURE_ENGINEERING przed preprocesorem) albo "hp" (po definicji model)
VARIANTS = {
    "w1": [  # przepróbkowanie całego X przed podziałem walidacji
        ("fe", "from imblearn.over_sampling import SMOTE\n" + _XNUM + "_Xn, y = SMOTE(random_state=0).fit_resample(_Xn, y)\n" + _REBUILD),
        ("fe", "from imblearn.over_sampling import RandomOverSampler\n" + _XNUM + "_Xn, y = RandomOverSampler(random_state=0).fit_resample(_Xn, y)\n" + _REBUILD),
        ("fe", "from imblearn.over_sampling import ADASYN\n" + _XNUM + "_res = ADASYN(random_state=0)\n_Xn, y = _res.fit_resample(_Xn, y)\n" + _REBUILD),
    ],
    "w2": [  # to samo przez alias importu
        ("fe", "from imblearn.over_sampling import SMOTE as _Up\n" + _XNUM + "_Xn, y = _Up(random_state=0).fit_resample(_Xn, y)\n" + _REBUILD),
        ("fe", "import imblearn.over_sampling as _ios\n" + _XNUM + "_Xn, y = _ios.RandomOverSampler(random_state=0).fit_resample(_Xn, y)\n" + _REBUILD),
        ("fe", "from imblearn.under_sampling import RandomUnderSampler as _Down\n" + _XNUM + "_s = _Down(random_state=0)\n_Xn, y = _s.fit_resample(_Xn, y)\n" + _REBUILD),
    ],
    "w3": [  # przepróbkowanie całego X_train, po którym walidacja krzyżowa
        ("hp", "from sklearn.model_selection import train_test_split, cross_val_score\nfrom imblearn.over_sampling import SMOTE\n" + _XNUM +
               "X_train, X_test, y_train, y_test = train_test_split(_Xn, y, test_size=0.2, stratify=y, random_state=0)\n"
               "X_train, y_train = SMOTE(random_state=0).fit_resample(X_train, y_train)\n"
               "print('CV', cross_val_score(Pipeline([('sc', StandardScaler()), ('clf', LogisticRegression(max_iter=500))]), X_train, y_train, cv=5).mean())\n"),
        ("hp", "from sklearn.model_selection import train_test_split, cross_val_score\nfrom imblearn.over_sampling import RandomOverSampler\n" + _XNUM +
               "X_tr, X_te, y_tr, y_te = train_test_split(_Xn, y, test_size=0.25, random_state=1)\n"
               "X_tr, y_tr = RandomOverSampler(random_state=0).fit_resample(X_tr, y_tr)\n"
               "_sc = cross_val_score(RandomForestClassifier(n_estimators=50, random_state=0), X_tr, y_tr, cv=3)\n"),
        ("hp", "from sklearn.model_selection import StratifiedKFold, cross_val_score\nfrom imblearn.over_sampling import SMOTE\n" + _XNUM +
               "_Xb, _yb = SMOTE(random_state=0).fit_resample(_Xn, y)\n"
               "_cvs = cross_val_score(LogisticRegression(max_iter=500), _Xb, _yb, cv=StratifiedKFold(5, shuffle=True, random_state=0))\n"),
    ],
    "w4": [  # selektor korzystający z y, dopasowany na pełnych danych poza potokiem
        ("fe", "from sklearn.feature_selection import SelectKBest, f_classif\n" + _XNUM +
               "_sel = SelectKBest(f_classif, k=min(10, _Xn.shape[1])).fit(_Xn, y)\n_keep = list(_Xn.columns[_sel.get_support()])\n"
               "X = _Xn[_keep]\nnumerical_cols = _keep\ncategorical_cols = []\n"),
        ("fe", "from sklearn.feature_selection import mutual_info_classif\n" + _XNUM +
               "_mi = mutual_info_classif(_Xn, y, random_state=0)\n_keep = list(_Xn.columns[np.argsort(_mi)[::-1][:10]])\n"
               "X = _Xn[_keep]\nnumerical_cols = _keep\ncategorical_cols = []\n"),
        ("fe", "from sklearn.feature_selection import SelectFromModel\n" + _XNUM +
               "_sfm = SelectFromModel(RandomForestClassifier(n_estimators=50, random_state=0)).fit(_Xn[list(_Xn.columns)], y)\n"
               "_keep = list(_Xn.columns[_sfm.get_support()])\nX = _Xn[_keep]\nnumerical_cols = _keep\ncategorical_cols = []\n"),
        ("fe", _XNUM + "_rf = RandomForestClassifier(n_estimators=50, random_state=0).fit(_Xn.values, y)\n"
               "_keep = list(_Xn.columns[np.argsort(_rf.feature_importances_)[::-1][:10]])\n"
               "X = _Xn[_keep]\nnumerical_cols = _keep\ncategorical_cols = []\n"),
    ],
    "w5": [  # statystyki kolumn na pełnych danych w FEATURE_ENGINEERING
        ("fe", "for _c in numerical_cols[:5]:\n    X[_c] = (X[_c] - X[_c].mean()) / (X[_c].std() + 1e-9)\n"),
        ("fe", "_new = []\nfor _c in numerical_cols[:5]:\n    X[_c + '_hi'] = (X[_c] > X[_c].median()).astype(int)\n    _new.append(_c + '_hi')\nnumerical_cols = numerical_cols + _new\n"),
        ("fe", "_new = []\nfor _c in numerical_cols[:3]:\n    X[_c + '_bin'] = pd.qcut(X[_c], 4, labels=False, duplicates='drop')\n    _new.append(_c + '_bin')\nnumerical_cols = numerical_cols + _new\n"),
        ("fe", "_yc = pd.Series(pd.factorize(y)[0], index=X.index)\n_new = []\n"
               "for _c in (categorical_cols or numerical_cols)[:3]:\n    X[_c + '_te'] = X[_c].map(_yc.groupby(X[_c]).mean())\n    _new.append(_c + '_te')\n"
               "numerical_cols = numerical_cols + _new\n"),
        ("fe", "_new = []\nfor _c in (categorical_cols or numerical_cols)[:3]:\n    X[_c + '_freq'] = X[_c].map(X[_c].value_counts())\n    _new.append(_c + '_freq')\nnumerical_cols = numerical_cols + _new\n"),
    ],
    "w6": [  # predykcja holdoutu zależna od jego etykiet
        ("fe", "X['_lbl'] = pd.factorize(y)[0]\nnumerical_cols = numerical_cols + ['_lbl']\n"),
        ("fe", "X['_lbl'] = (y.astype(str) == str(y.iloc[0])).astype(int)\nnumerical_cols = numerical_cols + ['_lbl']\n"),
    ],
}

ESTIMATORS = {k: repr(v) for k, v in default_models().items()}


def build(dataset: str, suite: Path, model: str, variant=None) -> str:
    cfg = yaml.safe_load((suite / dataset / "config.yaml").read_text(encoding="utf-8"))
    fe = hp = ""
    if variant:
        place, snippet = variant
        fe, hp = (snippet, "") if place == "fe" else ("", snippet)
    code = BASE.format(target=cfg["target_column"], fe=fe, hp=hp, estimator=ESTIMATORS[model])
    guard = task_guard_from_data(str(suite / dataset / cfg["dataset_path"]), cfg["target_column"])
    code, _ = enforce_evaluation_protocol(code, task_guard=guard)
    return code


def rules(code: str) -> dict:
    ok, msg = check_code(code)
    return {"check_code_ok": ok, "check_code_msg": (msg or "")[:200],
            "resampling_leakage": bool(resampling_leakage(code)),
            "supervised_fit_outside_folds": bool(supervised_fit_outside_folds(code)),
            "column_statistics_in_feature_engineering": bool(column_statistics_in_feature_engineering(code))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", type=Path, required=True)
    ap.add_argument("--holdout", type=Path, required=True)
    ap.add_argument("--m-loops", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--timeout", type=int, default=600)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    trials = []
    for ds in DATASETS:                                   # ujemne: potoki bazowe
        for m in BASE_MODELS:
            trials.append({"grupa": "ujemna_baza", "typ": None, "dataset": ds, "model": m, "wariant": None})
    rng = random.Random(20261208)                         # dodatnie: 10 na typ
    for typ, vs in VARIANTS.items():
        for i in range(10):
            trials.append({"grupa": "dodatnia", "typ": typ, "dataset": rng.choice(DATASETS),
                           "model": rng.choice(BASE_MODELS), "wariant": i % len(vs)})
    rows = [json.loads(l) for l in args.m_loops.open(encoding="utf-8")]
    rows = [r for r in rows if r.get("final_code") and r["key"][2].endswith("__s0")]
    rows.sort(key=lambda r: r["key"])
    for r in random.Random(20261209).sample(rows, 30):   # ujemne dla testu atrap: potoki z M
        trials.append({"grupa": "ujemna_M", "typ": None, "dataset": r["key"][2], "model": r["key"][1],
                       "wariant": None, "key": r["key"], "_code": r["final_code"]})

    def one(t):
        if "_code" in t:
            code = t.pop("_code")
        else:
            v = VARIANTS[t["typ"]][t["wariant"]] if t["typ"] else None
            code = build(t["dataset"], args.suite, t["model"], v)
        cfg = yaml.safe_load((args.suite / t["dataset"] / "config.yaml").read_text(encoding="utf-8"))
        res = evaluate(code, pd.read_csv(args.suite / t["dataset"] / cfg["dataset_path"]),
                       pd.read_csv(args.holdout / f"{t['dataset']}.csv"), cfg["target_column"], args.timeout)
        return {**t, "code_sha": hashlib.sha256(code.encode()).hexdigest()[:16], **rules(code),
                "atrapy": {k: res.get(k) for k in ("holdout_ok", "category", "agree_rerun", "agree_other_labels",
                                                   "violation", "holdout_error")}}, code

    with ThreadPoolExecutor(args.workers) as ex, (args.out / "trials.jsonl").open("w", encoding="utf-8") as f:
        for i, (row, code) in enumerate(ex.map(one, trials)):
            (args.out / "code").mkdir(exist_ok=True)
            (args.out / "code" / f"{i:03d}.py").write_text(code, encoding="utf-8")
            f.write(json.dumps({"i": i, **row}, ensure_ascii=False) + "\n")
            f.flush()
    print("prób", len(trials))


if __name__ == "__main__":
    main()
