# === IMPORTS_START ===
import random
import numpy as np
import pandas as pd
import json
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, OneHotEncoder, PowerTransformer
from sklearn.feature_selection import VarianceThreshold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.preprocessing import LabelEncoder

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
# === IMPORTS_END ===

# === DATA_LOADING_START ===
# Load the dataset
data = pd.read_csv('data.csv')
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# === FEATURE_ENGINEERING_START ===
# Define y and X per CRITICAL CODING INSTRUCTION 6.1, 6.2
y = data['Class']
X = data.drop(columns=['Class'])

# CRITICAL CODING INSTRUCTION 6.3 – DROP METADATA FIRST (use errors='ignore')
X = X.drop(columns=['StudyID', 'Age.3.categories'], errors='ignore')

# Encode target variable to numeric labels
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# Identify original 41 numeric descriptors (all columns are numeric after metadata drop)
numeric_cols = X.select_dtypes(include=['number']).columns.tolist()

# --- Domain‑driven derived features ---
# 1) LogP (V5) to molecular weight (V15) ratio – high ratio indicates strong lipophilicity, often linked to bioaccumulation.
X['logP_to_MW_ratio'] = X['V5'] / (X['V15'] + 1e-6)
# 2) Rotatable bonds (V7) over torsional strain (V37) – more rotatable bonds relative to strain suggest higher flexibility.
X['rotatable_over_strain'] = X['V7'] / (X['V37'] + 1e-6)
# 3) Aromatic ring count (V3) to heteroatom count (V41) ratio – proxies aromatic nitrogen/oxygen content, affecting polarity.
X['aromaticity_heteroatom_ratio'] = X['V3'] / (X['V41'] + 1e-6)
# 4) Topological polar surface area proxy – sum of oxygen/nitrogen contributions (V11 + V39) normalized by MW.
X['TPSA_proxy'] = (X['V11'] + X['V39']) / (X['V15'] + 1e-6)
# 5) Binary H‑bond donor presence – V4 > 0 indicates donor atoms, important for hydrogen‑bonding interactions.
X['HBD_present'] = (X['V4'] > 0).astype(int)
# 6) Flexibility index – rotatable bonds (V7) weighted by aromatic ring count (V3).
X['flexibility_index'] = X['V7'] * (1 + X['V3'])
# 7) LogS predictor – polar surface (V1) over size (V23) – crude estimate of aqueous solubility.
X['logS_predictor'] = X['V1'] / (X['V23'] + 1e-6)
# 8) QED‑like score – geometric mean of key descriptor products.
X['QED_like_score'] = np.sqrt((X['V13'] * X['V17'] * X['V22']) / (X['V15'] + 1e-6))
# 9) Aromaticity proxy – aromatic carbons (V3) over total carbons (V15).
X['aromaticity_proxy'] = X['V3'] / (X['V15'] + 1e-6)
# 10) Lipophilicity index – logP (V5) scaled by log(MW) to capture size‑dependent lipophilicity.
X['lipophilicity_index'] = X['V5'] * np.log1p(X['V15'])
# 11) H‑bond acceptor count proxy – sum of oxygen/nitrogen contributions (V11 + V39) as a binary flag.
X['acceptor_count'] = (X['V11'] + X['V39'] > 0).astype(int)
# 12) Molecular size‑to‑polarity ratio – MW (V15) over polar surface (V1) for overall size vs. polarity balance.
X['size_polarity_ratio'] = X['V15'] / (X['V1'] + 1e-6)
# 13) Rotatable bonds minus strain – difference highlights molecules with many flexible bonds but low strain.
X['rotatable_minus_strain'] = X['V7'] - X['V37']
# 14) Binary flag for presence of low‑molecular‑weight fragments – V23 < 10 indicates small fragments.
X['small_fragment'] = (X['V23'] < 10).astype(int)
# 15) Charge density proxy – sum of charged groups (V4 + V12) normalized by MW.
X['charge_density'] = (X['V4'] + X['V12']) / (X['V15'] + 1e-6)
# 16) LogP variance across fragments – V5 * (1 ‑ V24) approximates variability of logP contributions.
X['logP_variance_proxy'] = X['V5'] * (1 - X['V24'])
# 17) Binary indicator for high polar surface – V1 > 5 as a threshold for polar interactions.
X['high_polar_surface'] = (X['V1'] > 5).astype(int)
# 18) Ratio of hydrogen bond donors to acceptors – V4 / (V11 + V39) for balance of H‑bonding capacity.
X['HBD_HBA_ratio'] = X['V4'] / (X['V11'] + X['V39'] + 1e-6)
# 19) Molecular complexity proxy – V3 * V7 (aromatic rings * rotatable bonds) for structural complexity.
X['complexity_proxy'] = X['V3'] * X['V7']
# 20) Binary flag for presence of halogens – V6 > 0 indicates halogen substitution.
X['halogen_present'] = (X['V6'] > 0).astype(int)

# After adding derived features, recompute numeric column list to include them
numeric_cols = X.select_dtypes(include=['number']).columns.tolist()

# • Apply VarianceThreshold to remove near‑constant features (including derived ones)
selector = VarianceThreshold()
if numeric_cols:
    X_sel = selector.fit_transform(X[numeric_cols])
    selected_names = np.array(numeric_cols)[selector.get_support()]
    X_num_sel_df = pd.DataFrame(X_sel, columns=selected_names, index=X.index)
else:
    X_num_sel_df = pd.DataFrame(index=X.index)

# • Drop specified high‑variance/uninformative columns (V41 and any others that may be constant)
X_num_sel_df = X_num_sel_df.drop(columns=['V41'], errors='ignore')

# • Recreate numeric and categorical lists for ColumnTransformer (no categorical columns present)
num_cols_final = X_num_sel_df.select_dtypes(include=['number']).columns.tolist()
cat_cols_final = X_num_sel_df.select_dtypes(include=['object', 'category']).columns.tolist()

# • Define preprocessor with PowerTransformer for numerical features (per new requirement)
preprocessor = ColumnTransformer(
    transformers=[
        ('num', Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('power', PowerTransformer(method='yeo-johnson', standardize=True)),
            ('scaler', RobustScaler())
        ]), num_cols_final),
        ('cat', Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ]), cat_cols_final)
    ],
    remainder='drop'
)
# === FEATURE_ENGINEERING_END ===
# === FEATURE_ENGINEERING_END ===

# === DATA_SPLITTING_START ===
# The evaluation protocol is fixed and injected by the framework.
# No train_test_split here: every fit happens inside a validation fold,
# so no row can influence the score computed on itself.
# === DATA_SPLITTING_END ===

# === SCALING_START ===
# Scaling is part of the pipeline inside the model definition; see ALGORITHM_SELECTION.
# === SCALING_END ===

# === ALGORITHM_SELECTION_START ===
# Using LogisticRegression as recommended (best measured accuracy).
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
model = ImbPipeline(steps=[
    ('preprocessor', preprocessor),
    ('sampler', SMOTE(random_state=RANDOM_SEED)),
    ('classifier', LogisticRegression(max_iter=1000, random_state=RANDOM_SEED))
])
# === HYPERPARAMETERS_END ===

# === MODEL_TRAINING_START ===
# Training happens inside each fold of the fixed protocol below.
# === MODEL_TRAINING_END ===

# === PREDICTION_START ===
# --- FIXED EVALUATION PROTOCOL - generated, not written by the model ---
# `model` must be an UNFITTED estimator or Pipeline carrying all preprocessing.
# It is cloned and refitted from scratch in every fold, so any scaling, resampling
# or feature selection it contains sees only that fold's training rows.
from sklearn.base import clone as _clone
from sklearn.model_selection import StratifiedKFold as _StratifiedKFold
import json as _json
from sklearn.metrics import (
    confusion_matrix as _confusion_matrix,
    accuracy_score as _accuracy_score,
    precision_score as _precision_score,
    recall_score as _recall_score,
    f1_score as _f1_score,
    roc_auc_score as _roc_auc_score,
)
import numpy as _np
import pandas as _pd
# --- STRAZNIK ZADANIA - generated, not written by the model ---
_guard_counts = sorted(_pd.Series(_np.asarray(y)).astype(str).value_counts().tolist())
if len(y) != 845 or _guard_counts != [283, 562]:
    raise RuntimeError(
        "ZMIANA ZADANIA: po wczytaniu danych jest " + str(len(y)) + " wierszy i liczności klas "
        + str(_guard_counts) + ", a dane wejściowe mają 845 wierszy i liczności [283, 562]. "
        "Nie usuwaj, nie podpróbkowuj ani nie dodawaj wierszy (braki uzupełniaj w Pipeline, "
        "resampling tylko wewnątrz Pipeline z imblearn, przy limicie czasu tańszy estymator) "
        "i nie łącz ani nie odrzucaj klas: ocena musi dotyczyć całego zadania.")
# --- KONIEC STRAZNIKA ---

# Etykiety tekstowe kodujemy raz, tutaj. XGBoost i LightGBM odrzucaja 'bus'/'van'
# (qwen na vehicle, 31.10.2026), a model jezykowy nie zawsze o tym pamieta. Nazwy
# klas wracaja w diagnostyce przez _lab, wiec prompt dalej widzi 'saab', nie '2'.
_le = None
if not _pd.api.types.is_numeric_dtype(_pd.Series(_np.asarray(y))):
    from sklearn.preprocessing import LabelEncoder as _LabelEncoder
    _le = _LabelEncoder().fit(_np.asarray(y).astype(str))
    y = _pd.Series(_le.transform(_np.asarray(y).astype(str)), index=getattr(y, "index", None))
_lab = (lambda _v: str(_le.classes_[int(_v)])) if _le is not None else str

_cv = _StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
_fold_scores = []
_true_parts, _pred_parts, _idx_parts = [], [], []

for _fold, (_tr, _te) in enumerate(_cv.split(X, y), 1):
    _X_tr = X.iloc[_tr] if hasattr(X, "iloc") else X[_tr]
    _X_te = X.iloc[_te] if hasattr(X, "iloc") else X[_te]
    _y_tr = y.iloc[_tr] if hasattr(y, "iloc") else y[_tr]
    _y_te = y.iloc[_te] if hasattr(y, "iloc") else y[_te]

    _est = _clone(model)
    _est.fit(_X_tr, _y_tr)
    _pred = _est.predict(_X_te)

    _acc = _accuracy_score(_y_te, _pred)
    _prec = _precision_score(_y_te, _pred, average="weighted", zero_division=0)
    _rec = _recall_score(_y_te, _pred, average="weighted", zero_division=0)
    _f1 = _f1_score(_y_te, _pred, average="weighted", zero_division=0)
    try:
        _proba = _est.predict_proba(_X_te)
        if _proba.shape[1] == 2:
            _auc = _roc_auc_score(_y_te, _proba[:, 1])
        else:
            _auc = _roc_auc_score(_y_te, _proba, multi_class="ovr", average="weighted")
    except Exception:
        _auc = 0.0

    _fold_scores.append((_acc, _prec, _rec, _f1, _auc))
    _true_parts.append(_np.asarray(_y_te))
    _pred_parts.append(_np.asarray(_pred))
    _idx_parts.append(_np.asarray(_te))
    print(f"Fold {_fold} Accuracy: {_acc}")
    print(f"Fold {_fold} Precision: {_prec}")
    print(f"Fold {_fold} Recall: {_rec}")
    print(f"Fold {_fold} F1 Score: {_f1}")
    print(f"Fold {_fold} ROC AUC: {_auc}")

_means = _np.array(_fold_scores).mean(axis=0)
print(f"Accuracy: {_means[0]}")
print(f"Precision: {_means[1]}")
print(f"Recall: {_means[2]}")
print(f"F1 Score: {_means[3]}")
print(f"ROC AUC: {_means[4]}")
print(f"Fold std: {_np.array(_fold_scores)[:, 0].std()}")

# Diagnostyka per klasa. Srednia wazona nie mowi, KTORE klasy zawodza - przy dziesieciu
# klasach "0,72" nie niesie zadnej wskazowki, a "klasa 2: recall 0,38, mylona z 3"
# wskazuje, co poprawiac. Format JSON, zeby generyczny parser metryk go nie przechwycil.
_all_true = _np.concatenate(_true_parts)
_all_pred = _np.concatenate(_pred_parts)
_labels = sorted(set(_all_true.tolist()))
_rec_pc = _recall_score(_all_true, _all_pred, labels=_labels, average=None, zero_division=0)
print("PER_CLASS_JSON: " + _json.dumps({
    "recall": {_lab(_l): round(float(_r), 4) for _l, _r in zip(_labels, _rec_pc)},
    "support": {_lab(_l): int((_all_true == _l).sum()) for _l in _labels},
}))

_cm = _confusion_matrix(_all_true, _all_pred, labels=_labels)
_conf = [[_lab(_a), _lab(_b), int(_cm[_i][_j])]
         for _i, _a in enumerate(_labels) for _j, _b in enumerate(_labels)
         if _i != _j and _cm[_i][_j] > 0]
_conf.sort(key=lambda _r: -_r[2])
print("CONFUSION_JSON: " + _json.dumps(_conf[:5]))

# Predykcje poza foldem na dysk: kazdy wiersz oceniony przez model, ktory go nie widzial.
# To surowiec do analizy bledow przez agenta (inspect_errors / query_data) - bez tego
# agent zna tylko liczbe pomylek, nie wiersze, ktore je tworza.
try:
    _oof = _pd.DataFrame({"row": _np.concatenate(_idx_parts),
                          "y_true": _all_true if _le is None else _le.classes_[_all_true.astype(int)],
                          "y_pred": _all_pred if _le is None else _le.classes_[_all_pred.astype(int)]}).sort_values("row")
    _oof.to_csv("oof_predictions.csv", index=False)
except Exception as _exc:
    print(f"OOF not saved: {_exc}")
# === PREDICTION_END ===

# === FEATURE_IMPORTANCE_START ===
# --- FEATURE IMPORTANCE - generated, not written by the model ---
try:
    _fi_est = _est
    _fi_est = getattr(_fi_est, "best_estimator_", _fi_est)
    if hasattr(_fi_est, "steps"):
        _fi_est = _fi_est.steps[-1][1]
    _fi_est = getattr(_fi_est, "best_estimator_", _fi_est)
    if hasattr(_fi_est, "feature_importances_"):
        _fi_vals = _np.asarray(_fi_est.feature_importances_, dtype=float)
    elif hasattr(_fi_est, "coef_"):
        _fi_vals = _np.abs(_np.atleast_2d(_np.asarray(_fi_est.coef_, dtype=float))).mean(axis=0)
    else:
        _fi_vals = None
    _fi_names = list(X.columns) if hasattr(X, "columns") else []
    if _fi_vals is not None and len(_fi_names) != len(_fi_vals):
        _fi_names = [f"f{_i}" for _i in range(len(_fi_vals))]
    _fi = ({} if _fi_vals is None else
           {str(_n): float(_v) for _n, _v in sorted(zip(_fi_names, _fi_vals), key=lambda _p: -_p[1])[:30]})
except Exception as _exc:
    print(f"Feature importance not computed: {_exc}")
    _fi = {}
with open("feature_importance.json", "w") as _f:
    _json.dump(_fi, _f)
# === FEATURE_IMPORTANCE_END ===