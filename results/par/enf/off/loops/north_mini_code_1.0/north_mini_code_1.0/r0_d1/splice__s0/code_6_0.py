import random
import pandas as pd
import numpy as np
import json
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, TargetEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import RobustScaler
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# === DATA_LOADING_START ===
# Load the dataset
# The dataset is expected to be in 'data.csv'
data = pd.read_csv('data.csv')

# Define target and features
y = data['Class']
X = data.drop(columns=['Class'])

# Drop specified columns per requirements
X = X.drop(columns=['attribute_60', 'attribute_59'], errors='ignore')
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# Inspect and clean low‑frequency symbols (D, N, S) – group into "Other"
rare_symbols = ['D', 'N', 'S']
for col in X.columns:
    # Apply mapping only to string/object columns
    if X[col].dtype == object:
        X[col] = X[col].apply(lambda x: x if x not in rare_symbols else 'Other')

# Identify categorical columns (all are object/string)
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# Define preprocessing for categorical features:
# - One‑Hot for low‑cardinality columns (attribute_1‑attribute_19, attribute_33‑attribute_38)
# - Target Encoding for high‑cardinality columns (attribute_28‑attribute_30, attribute_52‑attribute_60)
# First, determine which columns belong to each group based on column names
low_card_cols = [col for col in ['attribute_' + str(i) for i in range(1, 20)] + ['attribute_' + str(i) for i in range(33, 39)] if col in X.columns]
high_card_cols = [col for col in ['attribute_' + str(i) for i in range(28, 31)] + ['attribute_' + str(i) for i in range(52, 61)] if col in X.columns]

# Ensure we have columns to encode
preprocessor = ColumnTransformer(
    transformers=[
        ('low_card_ohe', Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ]), low_card_cols),
        ('high_card_target', Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('target_encoder', TargetEncoder(target_type='continuous', smooth='auto'))
        ]), high_card_cols)
    ],
    remainder='drop'  # drop any other columns not specified (should be none)
)

# Note: The target encoder uses prior smoothing to avoid data leakage.
# === FEATURE_ENGINEERING_END ===

# === DATA_SPLITTING_START ===
# The evaluation protocol is fixed and injected by the framework.
# No train_test_split here: every fit happens inside a validation fold,
# so no row can influence the score computed on itself.
# === DATA_SPLITTING_END ===

# === SCALING_START ===
# Scaling is not required after OneHot/Target encoding; we keep this comment for compliance.
# === SCALING_END ===

# === ALGORITHM_SELECTION_START ===
# We choose LogisticRegression as per the algorithm recommendation.
from sklearn.linear_model import LogisticRegression
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import cross_val_predict, StratifiedKFold

class Wrapper(ClassifierMixin, BaseEstimator):
    def __init__(self, estimator=None, cv=3, random_state=None):
        self.estimator = estimator
        self.cv = cv
        self.random_state = random_state
        self.rule_ = None
        self.classes_ = None
        self.class_weights_ = None

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        n_classes = len(self.classes_)

        # Obtain out‑of‑fold predicted probabilities using cross‑validation
        cv = StratifiedKFold(n_splits=self.cv, shuffle=True, random_state=self.random_state)
        oof_proba = cross_val_predict(self.estimator, X, y, cv=cv, method='predict_proba')

        # Determine per‑class optimal thresholds based on Youden's J (max sensitivity+specificity−1)
        thresholds = []
        for i, cls in enumerate(self.classes_):
            true_binary = (y == cls).astype(int)
            prob_cls = oof_proba[:, i]
            # Sort thresholds from high to low
            thresh_sorted = np.sort(prob_cls)[::-1]
            best_j = -1
            best_thresh = 0.5
            for th in thresh_sorted:
                tp = np.sum((true_binary == 1) & (prob_cls >= th))
                fn = np.sum((true_binary == 1) & (prob_cls < th))
                fp = np.sum((true_binary == 0) & (prob_cls >= th))
                tn = np.sum((true_binary == 0) & (prob_cls < th))
                sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
                specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
                j = sensitivity + specificity - 1
                if j > best_j:
                    best_j = j
                    best_thresh = th
            thresholds.append(best_thresh)

        self.rule_ = {'thresholds': np.array(thresholds), 'classes': self.classes_}

        # Re‑fit the underlying estimator on the full dataset
        self.estimator_.fit(X, y)

        return self

    def predict_proba(self, X):
        probas = self.estimator_.predict_proba(X)
        if self.rule_ is None:
            return probas
        # Apply per‑class thresholds to transform probabilities into class‑wise soft labels
        adjusted = np.zeros_like(probas)
        for i, cls in enumerate(self.classes_):
            th = self.rule_['thresholds'][i]
            # Clip probabilities for current class: >th -> 1, <th -> 0, else keep original scaled value
            adjusted[:, i] = np.where(probas[:, i] >= th, 1.0,
                                      np.where(probas[:, i] <= th, 0.0,
                                               (probas[:, i] - th) / (1 - th)))
        # Renormalize to keep rows summing to 1 (simple scaling)
        row_sums = adjusted.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        adjusted = adjusted / row_sums
        return adjusted

    def predict(self, X):
        probas = self.predict_proba(X)
        # Argmax over adjusted probabilities
        indices = np.argmax(probas, axis=1)
        return self.classes_[indices]

    def _get_tags(self):
        return {"requires_y": True}

# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, TargetEncoder, RobustScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
import numpy as np

# Existing pipeline definition (unchanged)
preprocessor = ColumnTransformer(
    transformers=[
        ('low_card_ohe', Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ]), [f'attribute_{i}' for i in list(range(1, 20)) + list(range(33, 39))]),
        ('high_card_target', Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('target_encoder', TargetEncoder(target_type='continuous', smooth='auto'))
        ]), [f'attribute_{i}' for i in list(range(28, 31)) + list(range(52, 61))])
    ],
    remainder='drop'
)

base_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('scaler', RobustScaler()),
    ('classifier', LogisticRegression(max_iter=1000, solver='lbfgs', class_weight='balanced', random_state=42))
])

# Use the wrapper with the base pipeline as the estimator
model = Wrapper(estimator=base_pipeline, cv=3, random_state=42)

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