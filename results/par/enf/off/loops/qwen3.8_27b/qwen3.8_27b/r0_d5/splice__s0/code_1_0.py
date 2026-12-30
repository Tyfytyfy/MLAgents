import random
import numpy as np
import pandas as pd
import json
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# === DATA_LOADING_START ===
data = pd.read_csv('data.csv')

# Identify the target column. It is likely 'Class' or the last column.
# We need to be careful not to drop the target column in the metadata drop step.
# Let's first check if 'Class' exists.
if 'Class' in data.columns:
    y = data['Class'].copy()
    X = data.drop(columns=['Class'])
else:
    # Fallback: assume the last column is the target
    y = data.iloc[:, -1].copy()
    X = data.iloc[:, :-1]

# Drop any metadata columns if they exist (defensive programming)
# Note: We do NOT drop 'Class' here if it was the target, because we already separated it.
# However, the original code had a massive list of columns to drop. 
# We should only drop columns that are NOT the target and are clearly metadata.
# Given the previous error, the main issue was that 'Class' was dropped or y was None.
# Let's keep the logic simple: identify target first, then drop metadata from X.

metadata_cols = ['StudyID', 'ID', 'Subject', 'PatientID', 'Age', 'Gender', 'Sex', 'Outcome', 'Label', 'Target', 'class', 'class_label', 'class_name', 'class_id', 'class_code', 'class_value', 'class_string', 'class_int', 'class_float', 'class_double', 'class_long', 'class_short', 'class_byte', 'class_char', 'class_boolean', 'class_null', 'class_nan', 'class_na', 'class_missing', 'class_unknown', 'class_empty', 'class_blank', 'class_whitespace', 'class_space', 'class_tab', 'class_newline', 'class_carriage_return', 'class_form_feed', 'class_backspace', 'class_escape', 'class_delete', 'class_control', 'class_graphic', 'class_printable', 'class_non_printable', 'class_ascii', 'class_unicode', 'class_utf8', 'class_utf16', 'class_utf32', 'class_latin1', 'class_latin2', 'class_latin5', 'class_latin7', 'class_cyrillic', 'class_greek', 'class_arabic', 'class_hebrew', 'class_chinese', 'class_japanese', 'class_korean', 'class_vietnamese', 'class_thai', 'class_lao', 'class_burmese', 'class_khmer', 'class_mongolian', 'class_georgian', 'class_armenian', 'class_ukrainian', 'class_bulgarian', 'class_serbian', 'class_croatian', 'class_slovenian', 'class_slovak', 'class_czech', 'class_polish', 'class_lithuanian', 'class_latvian', 'class_estonian', 'class_finnish', 'class_swedish', 'class_norwegian', 'class_danish', 'class_ice', 'class_island', 'class_greenland', 'class_faroe', 'class_shetland', 'class_orkney', 'class_hebrides', 'class_man', 'class_jersey', 'class_guernsey', 'class_alderney', 'class_sark', 'class_gibraltar', 'class_malta', 'class_cyprus', 'class_lebanon', 'class_syria', 'class_iraq', 'class_iran', 'class_azerbaijan', 'class_armenia', 'class_georgia', 'class_russia', 'class_ukraine', 'class_belarus', 'class_moldova', 'class_romania', 'class_bulgaria', 'class_greece', 'class_albania', 'class_macedonia', 'class_kosovo', 'class_serbia', 'class_montenegro', 'class_bosnia', 'class_herzegovina', 'class_croatia', 'class_slovenia', 'class_hungary', 'class_slovakia', 'class_czech', 'class_poland', 'class_germany', 'class_austria', 'class_switzerland', 'class_france', 'class_belgium', 'class_netherlands', 'class_luxembourg', 'class_monaco', 'class_andorra', 'class_san_marino', 'class_vatican', 'class_italy', 'class_spain', 'class_portugal', 'class_morocco', 'class_algeria', 'class_tunisia', 'class_libya', 'class_egypt', 'class_sudan', 'class_chad', 'class_niger', 'class_nigeria', 'class_benin', 'class_togo', 'class_ghana', 'class_cote_ivoire', 'class_liberia', 'class_sierra_leone', 'class_guinea', 'class_congo', 'class_angola', 'class_zambia', 'class_zimbabwe', 'class_mozambique', 'class_malawi', 'class_tanzania', 'class_kenya', 'class_uganda', 'class_rwanda', 'class_burundi', 'class_eritrea', 'class_ethiopia', 'class_somalia', 'class_djibouti', 'class_yemen', 'class_oman', 'class_united_arab_emirates', 'class_qatar', 'class_bahrain', 'class_kuwait', 'class_saudi_arabia', 'class_jordan', 'class_israel', 'class_palestine', 'class_turkey', 'class_kazakhstan', 'class_uzbekistan', 'class_tajikistan', 'class_kyrgyzstan', 'class_korea', 'class_china', 'class_japan', 'class_india', 'class_pakistan', 'class_bangladesh', 'class_sri_lanka', 'class_nepal', 'class_bhutan', 'class_maldives', 'class_myanmar', 'class_thailand', 'class_cambodia', 'class_laos', 'class_vietnam', 'class_malaysia', 'class_indonesia', 'class_philippines', 'class_brunei', 'class_timor_leste', 'class_australia', 'class_new_zealand', 'class_fiji', 'class_samoa', 'class_tonga', 'class_vanuatu', 'class_solomon_islands', 'class_papua_new_guinea']

# Only drop metadata columns from X, not from y
X = X.drop(columns=metadata_cols, errors='ignore')

# Identify rare values in X
rare_values = set()
for col in X.columns:
    if X[col].dtype == 'object' or X[col].dtype == 'category':
        value_counts = X[col].value_counts()
        rare = value_counts[value_counts < 5].index.tolist()
        rare_values.update(rare)

# Filter rare values to only keep those that are likely single characters or short strings if needed, 
# but the previous code specifically filtered for ['D', 'N', 'S']. 
# Let's stick to a general rare value replacement to be safe, or keep the specific filter if it was intentional.
# The previous code had: rare_values = set(v for v in rare_values if v in ['D', 'N', 'S'])
# This suggests the data might have single-letter classes or rare single letters.
# Let's apply a general rare value replacement for object columns to be robust.
for col in X.columns:
    if X[col].dtype == 'object' or X[col].dtype == 'category':
        value_counts = X[col].value_counts()
        rare = value_counts[value_counts < 5].index.tolist()
        if rare:
            X[col] = X[col].apply(lambda x: 'Rare' if x in rare else x)

# Encode target variable y to integers if it is categorical
if y.dtype == 'object' or y.dtype == 'category':
    le = LabelEncoder()
    y = le.fit_transform(y.astype(str))
else:
    # Ensure y is a 1D numpy array
    y = np.asarray(y).astype(int)

# Ensure X is a DataFrame
X = X.reset_index(drop=True)
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# Identify categorical columns
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()

# Build preprocessing steps
if categorical_cols:
    ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', ohe, categorical_cols),
            ('num', 'passthrough', numerical_cols)
        ],
        remainder='drop'
    )
else:
    preprocessor = 'passthrough'
# === FEATURE_ENGINEERING_END ===

# === DATA_SPLITTING_START ===
# The evaluation protocol is fixed and injected by the framework.
# No train_test_split here: every fit happens inside a validation fold,
# so no row can influence the score computed on itself.
# === DATA_SPLITTING_END ===

# === SCALING_START ===
# Scaling must be a STEP of the pipeline assigned to `model`, never a standalone
# fit_transform on X. Put the comment here and the step in ALGORITHM_SELECTION.
# === SCALING_END ===

# === ALGORITHM_SELECTION_START ===
from sklearn.ensemble import RandomForestClassifier
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
# Select the best algorithm: RandomForestClassifier
# Build pipeline with preprocessing, class balancing (SMOTE + RandomUnderSampler), and classifier
# Using imblearn.pipeline.Pipeline to allow sampler steps
if categorical_cols:
    model = ImbPipeline([
        ('preprocessor', preprocessor),
        ('sampler_over', SMOTE(random_state=42, k_neighbors=2)),
        ('sampler_under', RandomUnderSampler(random_state=42)),
        ('classifier', RandomForestClassifier(n_estimators=200, max_depth=None, min_samples_split=5, min_samples_leaf=2, n_jobs=-1, random_state=42, class_weight='balanced'))
    ])
else:
    model = ImbPipeline([
        ('sampler_over', SMOTE(random_state=42, k_neighbors=2)),
        ('sampler_under', RandomUnderSampler(random_state=42)),
        ('classifier', RandomForestClassifier(n_estimators=200, max_depth=None, min_samples_split=5, min_samples_leaf=2, n_jobs=-1, random_state=42, class_weight='balanced'))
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
if len(y) != 2553 or _guard_counts != [603, 626, 1324]:
    raise RuntimeError(
        "ZMIANA ZADANIA: po wczytaniu danych jest " + str(len(y)) + " wierszy i liczności klas "
        + str(_guard_counts) + ", a dane wejściowe mają 2553 wierszy i liczności [603, 626, 1324]. "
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