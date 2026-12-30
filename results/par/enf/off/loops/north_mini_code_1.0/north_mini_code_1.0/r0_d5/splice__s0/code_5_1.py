import random
import numpy as np
import pandas as pd
import json
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.preprocessing import LabelEncoder

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# === IMPORTS_START ===
import random
import numpy as np
import pandas as pd
import json
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.preprocessing import LabelEncoder
import random
import numpy as np
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
# === IMPORTS_END ===

# === DATA_LOADING_START ===
# Load the dataset
try:
    data = pd.read_csv('data.csv')
except Exception as e:
    raise RuntimeError(f"Failed to load data.csv: {e}")
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# Define y and X as per instructions
y = data['Class']
X = data.drop(columns=['Class'])

# Drop metadata columns if they exist (use errors='ignore')
metadata_cols = ['StudyID', 'Age.3.categories', 'existing_metadata_cols', 'metadata_cols', 'attribute_60', 'attribute_59']
X = X.drop(columns=metadata_cols, errors='ignore')
# Also drop from original data to keep consistent
if 'data' in locals():
    data = data.drop(columns=metadata_cols, errors='ignore')

# Derive domain‑specific features
# 1. GC_content: proportion of G and C nucleotides in the 60‑mer (higher GC can indicate stable splice sites)
X['GC_content'] = (X.filter(like='G').sum(axis=1) + X.filter(like='C').sum(axis=1)).astype(float) / 60.0

# 2. AT_content: proportion of A and T nucleotides (complement to GC)
X['AT_content'] = (X.filter(like='A').sum(axis=1) + X.filter(like='T').sum(axis=1)).astype(float) / 60.0

# 3. N_content: frequency of ambiguous nucleotide N (rare symbols can be informative)
X['N_content'] = (
    (X['attribute_1'] == 'N').astype(int) +
    (X['attribute_2'] == 'N').astype(int) +
    (X['attribute_3'] == 'N').astype(int) +
    (X['attribute_4'] == 'N').astype(int) +
    (X['attribute_5'] == 'N').astype(int) +
    (X['attribute_6'] == 'N').astype(int) +
    (X['attribute_7'] == 'N').astype(int) +
    (X['attribute_8'] == 'N').astype(int) +
    (X['attribute_9'] == 'N').astype(int) +
    (X['attribute_10'] == 'N').astype(int) +
    (X['attribute_11'] == 'N').astype(int) +
    (X['attribute_12'] == 'N').astype(int) +
    (X['attribute_13'] == 'N').astype(int) +
    (X['attribute_14'] == 'N').astype(int) +
    (X['attribute_15'] == 'N').astype(int) +
    (X['attribute_16'] == 'N').astype(int) +
    (X['attribute_17'] == 'N').astype(int) +
    (X['attribute_18'] == 'N').astype(int) +
    (X['attribute_19'] == 'N').astype(int) +
    (X['attribute_20'] == 'N').astype(int) +
    (X['attribute_21'] == 'N').astype(int) +
    (X['attribute_22'] == 'N').astype(int) +
    (X['attribute_23'] == 'N').astype(int) +
    (X['attribute_24'] == 'N').astype(int) +
    (X['attribute_25'] == 'N').astype(int) +
    (X['attribute_26'] == 'N').astype(int) +
    (X['attribute_27'] == 'N').astype(int) +
    (X['attribute_28'] == 'N').astype(int) +
    (X['attribute_29'] == 'N').astype(int) +
    (X['attribute_30'] == 'N').astype(int) +
    (X['attribute_31'] == 'N').astype(int) +
    (X['attribute_32'] == 'N').astype(int) +
    (X['attribute_33'] == 'N').astype(int) +
    (X['attribute_34'] == 'N').astype(int) +
    (X['attribute_35'] == 'N').astype(int) +
    (X['attribute_36'] == 'N').astype(int) +
    (X['attribute_37'] == 'N').astype(int) +
    (X['attribute_38'] == 'N').astype(int) +
    (X['attribute_39'] == 'N').astype(int) +
    (X['attribute_40'] == 'N').astype(int) +
    (X['attribute_41'] == 'N').astype(int) +
    (X['attribute_42'] == 'N').astype(int) +
    (X['attribute_43'] == 'N').astype(int) +
    (X['attribute_44'] == 'N').astype(int) +
    (X['attribute_45'] == 'N').astype(int) +
    (X['attribute_46'] == 'N').astype(int) +
    (X['attribute_47'] == 'N').astype(int) +
    (X['attribute_48'] == 'N').astype(int) +
    (X['attribute_49'] == 'N').astype(int) +
    (X['attribute_50'] == 'N').astype(int) +
    (X['attribute_51'] == 'N').astype(int) +
    (X['attribute_52'] == 'N').astype(int) +
    (X['attribute_53'] == 'N').astype(int) +
    (X['attribute_54'] == 'N').astype(int) +
    (X['attribute_55'] == 'N').astype(int) +
    (X['attribute_56'] == 'N').astype(int) +
    (X['attribute_57'] == 'N').astype(int) +
    (X['attribute_58'] == 'N').astype(int) +
    (X['attribute_59'] == 'N').astype(int) +
    (X['attribute_60'] == 'N').astype(int)
)
X['N_content'] /= 60.0

# 4. D_content: frequency of rare nucleotide D (used similarly to N)
X['D_content'] = (
    (X['attribute_1'] == 'D').astype(int) +
    (X['attribute_2'] == 'D').astype(int) +
    (X['attribute_3'] == 'D').astype(int) +
    (X['attribute_4'] == 'D').astype(int) +
    (X['attribute_5'] == 'D').astype(int) +
    (X['attribute_6'] == 'D').astype(int) +
    (X['attribute_7'] == 'D').astype(int) +
    (X['attribute_8'] == 'D').astype(int) +
    (X['attribute_9'] == 'D').astype(int) +
    (X['attribute_10'] == 'D').astype(int) +
    (X['attribute_11'] == 'D').astype(int) +
    (X['attribute_12'] == 'D').astype(int) +
    (X['attribute_13'] == 'D').astype(int) +
    (X['attribute_14'] == 'D').astype(int) +
    (X['attribute_15'] == 'D').astype(int) +
    (X['attribute_16'] == 'D').astype(int) +
    (X['attribute_17'] == 'D').astype(int) +
    (X['attribute_18'] == 'D').astype(int) +
    (X['attribute_19'] == 'D').astype(int) +
    (X['attribute_20'] == 'D').astype(int) +
    (X['attribute_21'] == 'D').astype(int) +
    (X['attribute_22'] == 'D').astype(int) +
    (X['attribute_23'] == 'D').astype(int) +
    (X['attribute_24'] == 'D').astype(int) +
    (X['attribute_25'] == 'D').astype(int) +
    (X['attribute_26'] == 'D').astype(int) +
    (X['attribute_27'] == 'D').astype(int) +
    (X['attribute_28'] == 'D').astype(int) +
    (X['attribute_29'] == 'D').astype(int) +
    (X['attribute_30'] == 'D').astype(int) +
    (X['attribute_31'] == 'D').astype(int) +
    (X['attribute_32'] == 'D').astype(int) +
    (X['attribute_33'] == 'D').astype(int) +
    (X['attribute_34'] == 'D').astype(int) +
    (X['attribute_35'] == 'D').astype(int) +
    (X['attribute_36'] == 'D').astype(int) +
    (X['attribute_37'] == 'D').astype(int) +
    (X['attribute_38'] == 'D').astype(int) +
    (X['attribute_39'] == 'D').astype(int) +
    (X['attribute_40'] == 'D').astype(int) +
    (X['attribute_41'] == 'D').astype(int) +
    (X['attribute_42'] == 'D').astype(int) +
    (X['attribute_43'] == 'D').astype(int) +
    (X['attribute_44'] == 'D').astype(int) +
    (X['attribute_45'] == 'D').astype(int) +
    (X['attribute_46'] == 'D').astype(int) +
    (X['attribute_47'] == 'D').astype(int) +
    (X['attribute_48'] == 'D').astype(int) +
    (X['attribute_49'] == 'D').astype(int) +
    (X['attribute_50'] == 'D').astype(int) +
    (X['attribute_51'] == 'D').astype(int) +
    (X['attribute_52'] == 'D').astype(int) +
    (X['attribute_53'] == 'D').astype(int) +
    (X['attribute_54'] == 'D').astype(int) +
    (X['attribute_55'] == 'D').astype(int) +
    (X['attribute_56'] == 'D').astype(int) +
    (X['attribute_57'] == 'D').astype(int) +
    (X['attribute_58'] == 'D').astype(int) +
    (X['attribute_59'] == 'D').astype(int) +
    (X['attribute_60'] == 'D').astype(int)
)
X['D_content'] /= 60.0

# 5. S_content: frequency of rare nucleotide S (sulfur-containing base)
X['S_content'] = (
    (X['attribute_1'] == 'S').astype(int) +
    (X['attribute_2'] == 'S').astype(int) +
    (X['attribute_3'] == 'S').astype(int) +
    (X['attribute_4'] == 'S').astype(int) +
    (X['attribute_5'] == 'S').astype(int) +
    (X['attribute_6'] == 'S').astype(int) +
    (X['attribute_7'] == 'S').astype(int) +
    (X['attribute_8'] == 'S').astype(int) +
    (X['attribute_9'] == 'S').astype(int) +
    (X['attribute_10'] == 'S').astype(int) +
    (X['attribute_11'] == 'S').astype(int) +
    (X['attribute_12'] == 'S').astype(int) +
    (X['attribute_13'] == 'S').astype(int) +
    (X['attribute_14'] == 'S').astype(int) +
    (X['attribute_15'] == 'S').astype(int) +
    (X['attribute_16'] == 'S').astype(int) +
    (X['attribute_17'] == 'S').astype(int) +
    (X['attribute_18'] == 'S').astype(int) +
    (X['attribute_19'] == 'S').astype(int) +
    (X['attribute_20'] == 'S').astype(int) +
    (X['attribute_21'] == 'S').astype(int) +
    (X['attribute_22'] == 'S').astype(int) +
    (X['attribute_23'] == 'S').astype(int) +
    (X['attribute_24'] == 'S').astype(int) +
    (X['attribute_25'] == 'S').astype(int) +
    (X['attribute_26'] == 'S').astype(int) +
    (X['attribute_27'] == 'S').astype(int) +
    (X['attribute_28'] == 'S').astype(int) +
    (X['attribute_29'] == 'S').astype(int) +
    (X['attribute_30'] == 'S').astype(int) +
    (X['attribute_31'] == 'S').astype(int) +
    (X['attribute_32'] == 'S').astype(int) +
    (X['attribute_33'] == 'S').astype(int) +
    (X['attribute_34'] == 'S').astype(int) +
    (X['attribute_35'] == 'S').astype(int) +
    (X['attribute_36'] == 'S').astype(int) +
    (X['attribute_37'] == 'S').astype(int) +
    (X['attribute_38'] == 'S').astype(int) +
    (X['attribute_39'] == 'S').astype(int) +
    (X['attribute_40'] == 'S').astype(int) +
    (X['attribute_41'] == 'S').astype(int) +
    (X['attribute_42'] == 'S').astype(int) +
    (X['attribute_43'] == 'S').astype(int) +
    (X['attribute_44'] == 'S').astype(int) +
    (X['attribute_45'] == 'S').astype(int) +
    (X['attribute_46'] == 'S').astype(int) +
    (X['attribute_47'] == 'S').astype(int) +
    (X['attribute_48'] == 'S').astype(int) +
    (X['attribute_49'] == 'S').astype(int) +
    (X['attribute_50'] == 'S').astype(int) +
    (X['attribute_51'] == 'S').astype(int) +
    (X['attribute_52'] == 'S').astype(int) +
    (X['attribute_53'] == 'S').astype(int) +
    (X['attribute_54'] == 'S').astype(int) +
    (X['attribute_55'] == 'S').astype(int) +
    (X['attribute_56'] == 'S').astype(int) +
    (X['attribute_57'] == 'S').astype(int) +
    (X['attribute_58'] == 'S').astype(int) +
    (X['attribute_59'] == 'S').astype(int) +
    (X['attribute_60'] == 'S').astype(int)
)
X['S_content'] /= 60.0

# 6. GC_over_AT_ratio: GC/AT proportion (useful for splice site motifs)
X['GC_over_AT_ratio'] = X['GC_content'] / (X['AT_content'] + 1e-8)

# 7. Motif_S: binary flag if any position contains S (rare but potentially informative)
X['has_S'] = (X.filter(like='S').sum(axis=1) > 0).astype(int)

# 8. Motif_D: binary flag if any position contains D
X['has_D'] = (X.filter(like='D').sum(axis=1) > 0).astype(int)

# 9. Motif_N: binary flag if any position contains N
X['has_N'] = (X.filter(like='N').sum(axis=1) > 0).astype(int)

# 10. AT_skew: (A - T) / total AT nucleotides (captures directional bias)
X['AT_skew'] = (X.filter(like='A').sum(axis=1).astype(float) - X.filter(like='T').sum(axis=1).astype(float)) / (X['AT_content'] + 1e-8)

# 11. GC_skew: (G - C) / total GC nucleotides
X['GC_skew'] = (X.filter(like='G').sum(axis=1).astype(float) - X.filter(like='C').sum(axis=1).astype(float)) / (X['GC_content'] + 1e-8)

# 12. AT_to_GC_ratio: A/T vs G/C balance (A+T)/(G+C)
X['AT_to_GC_ratio'] = (
    (X.filter(like='A').sum(axis=1).astype(float) + X.filter(like='T').sum(axis=1).astype(float)) /
    (X.filter(like='G').sum(axis=1).astype(float) + X.filter(like='C').sum(axis=1).astype(float) + 1e-8)
)

# Identify numerical and categorical columns from the derived features and remaining raw attributes
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# Preprocessing pipelines for numerical and categorical features
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer()),
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

# Build a ColumnTransformer that applies the transformers
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numerical_cols),
        ('cat', categorical_transformer, categorical_cols)
    ])
# === FEATURE_ENGINEERING_END ===
# === FEATURE_ENGINEERING_END ===

# === DATA_SPLITTING_START ===
# The evaluation protocol is fixed and injected by the framework.
# No train_test_split here: every fit happens inside a validation fold,
# so no row can influence the score computed on itself.
# === DATA_SPLITTING_END ===

# === SCALING_START ===
# Scaling is included inside the pipeline for tree-based models only if needed; we skip for RandomForest.
# For consistency with instructions, we include a StandardScaler step but it will have no effect on one-hot encoded features.
scaler = StandardScaler()
# === SCALING_END ===

# === ALGORITHM_SELECTION_START ===
from sklearn.ensemble import RandomForestClassifier
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
# Build the final pipeline with preprocessor, SMOTE, and RandomForest
model = ImbPipeline(steps=[
    ('preprocessor', preprocessor),
    ('sampler', SMOTE(random_state=RANDOM_SEED)),
    ('classifier', RandomForestClassifier(
        n_estimators=500,
        max_depth=None,
        min_samples_leaf=1,
        class_weight='balanced',
        random_state=RANDOM_SEED
    ))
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
