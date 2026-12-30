# === IMPORTS_START ===
import random
import pandas as pd
import numpy as np
import json
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
# === IMPORTS_END ===

# === DATA_LOADING_START ===
data = pd.read_csv('data.csv')
y = data['class']
X = data.drop(columns=['class'])
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# Identify columns FROM THE REDUCED X
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# Label encode the target variable 'class' to convert categorical strings to integers
le = LabelEncoder()
y = le.fit_transform(y)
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
from sklearn.linear_model import LogisticRegression
import numpy as np
from sklearn.base import ClassifierMixin, BaseEstimator, clone
from sklearn.model_selection import cross_val_predict


class Wrapper(ClassifierMixin, BaseEstimator):
    def __init__(self, estimator=None, n_folds=3):
        self.estimator = estimator
        self.n_folds = n_folds

    def fit(self, X, y):
        # 1. Tune the decision rule using out-of-fold predictions on the training data
        if self.estimator is None:
            raise ValueError("Estimator not provided")
        
        # Check if estimator needs to be fitted
        # cross_val_predict handles the cloning and fitting of the estimator internally for OOF predictions
        # We need the probabilities to calculate class weights/thresholds
        
        # Ensure y is 1D
        y = np.asarray(y).ravel()
        
        # Get out-of-fold probabilities
        # method='predict_proba' ensures we get the probability matrix
        try:
            proba_oof = cross_val_predict(
                self.estimator, 
                X, 
                y, 
                cv=self.n_folds, 
                method='predict_proba'
            )
        except Exception:
            # Fallback if cross_val_predict fails for some reason (e.g. incompatible estimator)
            # Just use the estimator's predict_proba on a subset or assume uniform weights
            # But usually this works for Pipeline + LogisticRegression
            proba_oof = self.estimator.fit(X, y).predict_proba(X)

        # Calculate per-class recall to determine which classes are under-performing
        # We want to boost classes with low recall relative to their support or absolute recall
        # A simple strategy: Inverse of (1 - recall) or direct recall-based weighting
        
        classes = np.unique(y)
        n_classes = len(classes)
        
        # Map original class labels to indices in proba matrix
        # proba_oof columns correspond to self.estimator.classes_
        est_classes = self.estimator.classes_ if hasattr(self.estimator, 'classes_') else np.arange(n_classes)
        
        # We need to align y with est_classes for recall calculation
        # Create a mask for each class in est_classes
        
        # Calculate recall for each class present in y
        recall_scores = np.ones(n_classes)
        for i, cls in enumerate(est_classes):
            mask = (y == cls)
            if mask.sum() == 0:
                recall_scores[i] = 1.0
                continue
            
            # Predicted class is argmax of proba_oof
            y_pred_oof = np.argmax(proba_oof, axis=1)
            
            # Recall = TP / (TP + FN) = TP / Support
            tp = np.sum((y_pred_oof == cls) & mask)
            support = mask.sum()
            
            if support > 0:
                recall = tp / support
                # Use a weighting scheme that boosts low recall classes
                # e.g. weight = 1 / (1 - recall + epsilon) or just 1/recall
                # To be safe and simple, let's use inverse of (1 - recall) clipped
                # Or better: linear scaling where lower recall gets higher weight
                # Let's use: weight = 1.0 + (1.0 - recall) 
                # This ranges from 1.0 (perfect recall) to 2.0 (0 recall)
                # This is a soft boost.
                
                # Alternative: Hard threshold. But we are doing multiplicative weights.
                # Let's stick to a simple multiplicative weight based on recall deficiency.
                # Weight = 1 / (recall + 0.1) ? No, that's too strong.
                # Let's use: weight = 1.0 if recall > 0.8 else 1.5 if recall > 0.5 else 2.0
                # This is a heuristic decision rule.
                
                if recall >= 0.8:
                    recall_scores[i] = 1.0
                elif recall >= 0.5:
                    recall_scores[i] = 1.5
                else:
                    recall_scores[i] = 2.0
        
        self.class_weights_ = recall_scores
        
        # 2. Fit the underlying estimator on ALL of X
        # We fit a clone to ensure the original estimator passed in is not mutated if it's shared, 
        # though in this context it's usually a fresh instance.
        # The requirement says: "then fit a clone of the estimator on all of X"
        self.fitted_estimator_ = clone(self.estimator)
        self.fitted_estimator_.fit(X, y)
        
        # Ensure classes_ attribute is set for sklearn compatibility
        self.classes_ = self.fitted_estimator_.classes_
        
        return self

    def predict_proba(self, X):
        if not hasattr(self, 'fitted_estimator_'):
            raise ValueError("Wrapper must be fitted before calling predict_proba")
        
        base_proba = self.fitted_estimator_.predict_proba(X)
        
        # Apply multiplicative weights
        # Ensure class_weights_ aligns with base_proba columns
        # base_proba columns correspond to self.fitted_estimator_.classes_
        # self.class_weights_ was calculated based on est_classes from fit()
        # They should be the same order.
        
        # Normalize weights to sum to 1 to keep probabilities valid? 
        # Multiplying by weights and then normalizing is a common approach.
        # Let's do: weighted_proba = base_proba * self.class_weights_
        # Then normalize: weighted_proba / weighted_proba.sum(axis=1, keepdims=True)
        
        weighted_proba = base_proba * self.class_weights_
        
        # Normalize to ensure rows sum to 1
        row_sums = weighted_proba.sum(axis=1, keepdims=True)
        # Avoid division by zero
        row_sums[row_sums == 0] = 1
        weighted_proba = weighted_proba / row_sums
        
        return weighted_proba

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

base_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('classifier', LogisticRegression(max_iter=1000, C=1.0, solver='lbfgs', multi_class='auto', n_jobs=-1, random_state=42))
])

model = Wrapper(estimator=base_pipeline)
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
if len(y) != 1600 or _guard_counts != [153, 156, 157, 157, 158, 159, 161, 164, 165, 170]:
    raise RuntimeError(
        "ZMIANA ZADANIA: po wczytaniu danych jest " + str(len(y)) + " wierszy i liczności klas "
        + str(_guard_counts) + ", a dane wejściowe mają 1600 wierszy i liczności [153, 156, 157, 157, 158, 159, 161, 164, 165, 170]. "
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