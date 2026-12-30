# === IMPORTS_START ===
import random
import numpy as np
import pandas as pd
import json
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, OneHotEncoder
from sklearn.feature_selection import VarianceThreshold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
# === IMPORTS_END ===

# === DATA_LOADING_START ===
# Load the dataset
data = pd.read_csv('data.csv')
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# Define y and X per CRITICAL CODING INSTRUCTION 6.1, 6.2
y = data['Class']
X = data.drop(columns=['Class'])

# CRITICAL CODING INSTRUCTION 6.3 – DROP METADATA FIRST (use errors='ignore')
X = X.drop(columns=['StudyID', 'Age.3.categories'], errors='ignore')

# Identify column types from the reduced X (post-metadata drop)
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# Apply VarianceThreshold to remove near-constant features
selector = VarianceThreshold()
if numerical_cols:
    X_sel = selector.fit_transform(X[numerical_cols])
    # Reconstruct DataFrame with selected column names
    selected_names = np.array(numerical_cols)[selector.get_support()]
    X_num_sel_df = pd.DataFrame(X_sel, columns=selected_names, index=X.index)
else:
    X_num_sel_df = pd.DataFrame(index=X.index)

# Combine selected numeric columns with any categorical columns (if present)
if categorical_cols:
    # Impute categorical columns
    cat_imputer = SimpleImputer(strategy='most_frequent')
    X_cat_imp = cat_imputer.fit_transform(X[categorical_cols])
    X_cat_df = pd.DataFrame(X_cat_imp, columns=categorical_cols, index=X.index)
    # One-hot encode categorical columns
    encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    X_cat_encoded = encoder.fit_transform(X_cat_df)
    cat_encoded_feature_names = encoder.get_feature_names_out(categorical_cols)
    X_cat_encoded_df = pd.DataFrame(X_cat_encoded, columns=cat_encoded_feature_names, index=X.index)
    # Merge numeric and encoded categorical features
    X_processed = pd.concat([X_num_sel_df, X_cat_encoded_df], axis=1)
else:
    X_processed = X_num_sel_df

# Drop specified features after processing
X_processed = X_processed.drop(columns=['V41'], errors='ignore')

# Prepare for pipeline – separate numeric and categorical for ColumnTransformer
# Recreate numeric and categorical lists from X_processed for the pipeline
num_cols_final = X_processed.select_dtypes(include=['number']).columns.tolist()
cat_cols_final = X_processed.select_dtypes(include=['object', 'category']).columns.tolist()

# Define preprocessor steps
preprocessor = ColumnTransformer(
    transformers=[
        ('num', Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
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
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import cross_val_predict
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted
from sklearn.utils import resample
import numpy as np
from collections import Counter

class Wrapper(ClassifierMixin, BaseEstimator):
    def __init__(self, estimator=None, n_threshold_adjustments=5, random_state=None):
        self.estimator = estimator
        self.n_threshold_adjustments = n_threshold_adjustments
        self.random_state = random_state
        self.class_weights_ = None
        self.thresholds_ = None
        self.classes_ = None

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        self.classes_ = np.unique(y)
        n_classes = len(self.classes_)

        # Obtain out-of-fold probabilities via cross-validation with the embedded estimator
        cv_probs = cross_val_predict(
            self.estimator, X, y, cv=3, method='predict_proba'
        )
        # Build per-class optimal thresholds using a simple heuristic (maximizing F1)
        self.thresholds_ = []
        self.class_weights_ = []
        for i, cls in enumerate(self.classes_):
            # Binary problem for each class vs rest
            y_bin = (y == cls).astype(int)
            probs = cv_probs[:, i] if cv_probs.shape[1] == n_classes else cv_probs[:, 1]
            # Generate candidate thresholds
            candidates = np.linspace(probs.min(), probs.max(), self.n_threshold_adjustments + 2)
            best_f1 = -1
            best_thr = 0.5
            for thr in candidates:
                y_pred = (probs >= thr).astype(int)
                # Compute F1 for this class ignoring zero division
                tp = ((y_pred == 1) & (y_bin == 1)).sum()
                fp = ((y_pred == 1) & (y_bin == 0)).sum()
                fn = ((y_pred == 0) & (y_bin == 1)).sum()
                prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
                if f1 > best_f1:
                    best_f1 = f1
                    best_thr = thr
            self.thresholds_.append(best_thr)
            # Weight for this class (inverse of threshold; lower threshold => higher weight)
            self.class_weights_.append(1.0 / (best_thr + 1e-6))
        # Normalize weights to sum to 1 for stability
        self.class_weights_ = np.array(self.class_weights_) / np.sum(self.class_weights_)

        # Re‑fit the base estimator on the whole dataset (as per spec)
        self.estimator_.fit(X, y)
        return self

    def predict_proba(self, X):
        check_is_fitted(self, 'estimator_')
        X = check_array(X)
        probs = self.estimator_.predict_proba(X)
        # If binary, probs shape (n_samples, 2); assume ordering matches self.classes_
        if probs.shape[1] == 2:
            # Adjust probabilities using per-class weights and thresholds
            adjusted = probs.copy()
            for i, thr in enumerate(self.thresholds_):
                # For binary case, i=0 corresponds to class 0, i=1 to class 1
                adjusted[:, i] = np.where(probs[:, i] >= thr, probs[:, i] * self.class_weights_[i], probs[:, i])
            # Renormalize to keep probabilities summing to 1
            adjusted = adjusted / adjusted.sum(axis=1, keepdims=True)
        else:
            # Multi‑class case – apply adjustments per class column
            adjusted = probs.copy()
            for i, thr in enumerate(self.thresholds_):
                adjusted[:, i] = np.where(probs[:, i] >= thr, probs[:, i] * self.class_weights_[i], probs[:, i])
            adjusted = adjusted / adjusted.sum(axis=1, keepdims=True)
        return adjusted

    def predict(self, X):
        proba = self.predict_proba(X)
        # Choose class with highest adjusted probability
        if proba.shape[1] == 2:
            preds = self.classes_[np.argmax(proba, axis=1)]
        else:
            preds = self.classes_[np.argmax(proba, axis=1)]
        return preds

# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
model = Wrapper(estimator=model)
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