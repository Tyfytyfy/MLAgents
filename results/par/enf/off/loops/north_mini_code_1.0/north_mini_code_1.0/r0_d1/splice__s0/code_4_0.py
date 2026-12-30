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
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import cross_val_predict
import numpy as np

class Wrapper(ClassifierMixin, BaseEstimator):
    def __init__(self, estimator=None):
        self.estimator = estimator
        # Rule parameters will be fitted during fit
        self.rule_ = None
        self.classes_ = None
        self.n_classes_ = None
        self.oof_probs_ = None
        self.oof_true_ = None
        self.tuned_thresholds_ = None
        self.tuned_weights_ = None

    def fit(self, X, y):
        # Store class labels
        self.classes_ = np.unique(y)
        self.n_classes_ = len(self.classes_)
        
        # Obtain out-of-fold predictions using 3-fold cross-validation with predict_proba
        # No row may score itself (cross_val_predict ensures this)
        self.oof_probs_ = cross_val_predict(
            self.estimator, X, y,
            cv=3,
            method='predict_proba'
        )
        self.oof_true_ = y.values if isinstance(y, pd.Series) else y
        
        # Tune decision rule based on OOF probabilities and true labels
        self._tune_rule()
        
        # Retrain the underlying estimator on the full dataset (clone to avoid side effects)
        self.estimator.fit(X, y)
        return self

    def _tune_rule(self):
        # For each class, compute optimal threshold and optional multiplicative weight
        # using the out-of-fold probabilities and true labels.
        # We'll adopt a simple per-class threshold that maximizes the F1 score per class.
        self.tuned_thresholds_ = {}
        self.tuned_weights_ = {}
        for idx, cls in enumerate(self.classes_):
            probs = self.oof_probs_[:, idx]
            true = (self.oof_true_ == cls).astype(int)
            # Find threshold that maximizes F1 for this class
            thresholds = np.unique(probs)
            best_f1 = -1
            best_thr = 0.5
            best_weight = 1.0
            for thr in thresholds:
                preds = (probs >= thr).astype(int)
                # Use per-class multiplicative weight to adjust decisions
                # The weight is derived from the class prior imbalance; we compute a simple weight
                # that equalizes expected counts across classes.
                # For simplicity, we set weight = 1.0 (no scaling) unless a custom rule is required.
                # We'll try weight scaling by class frequency to counter imbalance.
                for weight in [0.5, 1.0, 2.0]:
                    # Apply weight to probability before thresholding
                    scaled_probs = probs ** weight
                    pred_weighted = (scaled_probs >= thr).astype(int)
                    # Compute F1 for this class (binary classification of cls vs rest)
                    # Use precision/recall with zero_division=0
                    precision = (pred_weighted * true).sum() / (pred_weighted.sum() + 1e-9)
                    recall = (pred_weighted * true).sum() / (true.sum() + 1e-9)
                    if precision + recall > 0:
                        f1 = 2 * precision * recall / (precision + recall)
                        if f1 > best_f1:
                            best_f1 = f1
                            best_thr = thr
                            best_weight = weight
            self.tuned_thresholds_[cls] = best_thr
            self.tuned_weights_[cls] = best_weight

    def predict_proba(self, X):
        # Get probabilities from underlying estimator
        probs = self.estimator.predict_proba(X)
        # Convert to array with class order consistent with self.classes_
        if hasattr(probs, 'toarray'):
            probs = probs.toarray()
        # Ensure columns match self.classes_
        # sklearn's predict_proba returns columns in the order of self.classes_
        # but we need to reorder if needed
        # For simplicity, we assume the estimator's predict_proba aligns with self.classes_
        # (since we cloned the original pipeline which uses the same ordering)
        return probs

    def predict(self, X):
        # Obtain probabilities, then apply per-class thresholds with weights
        probs = self.predict_proba(X)
        # probs shape: (n_samples, n_classes)
        # Apply per-class scaling and thresholding
        preds = []
        for i, cls in enumerate(self.classes_):
            weight = self.tuned_weights_[cls]
            thr = self.tuned_thresholds_[cls]
            # Scale probabilities
            scaled = probs[:, i] ** weight
            pred = (scaled >= thr).astype(int)
            preds.append(pred)
        # Convert to labels (multilabel if multiple classes could be predicted)
        # For single-label classification, we pick the class with highest scaled score.
        # We'll implement a majority vote: each class can be independently predicted,
        # but typically we want a single label. We'll choose the class with the highest
        # weighted probability after scaling.
        # Compute final scores: scaled probability per class
        scores = np.array([probs[:, i] ** self.tuned_weights_[cls] for i, cls in enumerate(self.classes_)])
        # Choose argmax across classes
        final_class_idx = np.argmax(scores, axis=0)
        return self.classes_[final_class_idx]

# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
from sklearn.linear_model import LogisticRegression
RANDOM_SEED = 42

# Build the pipeline with the preprocessor and classifier
model = Wrapper(estimator=Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(max_iter=1000, solver='lbfgs', class_weight='balanced', random_state=RANDOM_SEED))
]))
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