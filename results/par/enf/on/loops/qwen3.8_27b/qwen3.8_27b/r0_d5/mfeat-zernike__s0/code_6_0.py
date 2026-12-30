# === IMPORTS_START ===
import random
import json
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder, MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
# === IMPORTS_END ===

# === DATA_LOADING_START ===
data = pd.read_csv('data.csv')

# Separate features and target
y = data['class']
X = data.drop(columns=['class'])

# Drop potential metadata columns safely
X = X.drop(columns=['StudyID', 'Age.3.categories', 'ID', 'sample_id'], errors='ignore')

# Identify column types
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# Label encode target variable
le = LabelEncoder()
y = le.fit_transform(y)
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# Feature engineering plan implemented via Pipeline steps below.
# No manual fit_transform on X here to avoid data leakage.
# === FEATURE_ENGINEERING_END ===

# === DATA_SPLITTING_START ===
# The evaluation protocol is fixed and injected by the framework.
# No train_test_split here: every fit happens inside a validation fold,
# so no row can influence the score computed on itself.
# === DATA_SPLITTING_END ===

# === SCALING_START ===
# Scaling is handled inside the Pipeline in the ALGORITHM_SELECTION section.
# === SCALING_END ===

# === ALGORITHM_SELECTION_START ===
from sklearn.linear_model import LogisticRegression
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import accuracy_score
import numpy as np

class Wrapper(ClassifierMixin, BaseEstimator):
    def __init__(self, estimator=None):
        self.estimator = estimator

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        n_classes = len(self.classes_)

        # Tune the decision rule using out-of-fold predictions on the training data
        # We use 3-fold CV to generate OOF probabilities to avoid leakage in tuning the weights
        # Note: cross_val_predict with method='predict_proba' returns shape (n_samples, n_classes)
        try:
            oof_proba = cross_val_predict(
                self.estimator, 
                X, 
                y, 
                cv=3, 
                method='predict_proba', 
                n_jobs=-1
            )
        except Exception:
            # Fallback if CV fails (e.g., due to small dataset or specific estimator issues)
            oof_proba = self.estimator.fit(X, y).predict_proba(X)

        # Initialize weights to 1.0 (neutral)
        weights = np.ones(n_classes)

        # Simple optimization: try to find weights that maximize accuracy on OOF data
        # Since we can't do complex optimization easily in a wrapper without adding heavy dependencies,
        # we will use a heuristic based on class imbalance or simple grid search if needed.
        # However, the prompt suggests "per-class multiplicative weights".
        # A robust simple approach: if a class is under-predicted in OOF, boost its weight slightly.
        # But a better approach for "decision rule" is often adjusting thresholds/weights.
        # Let's stick to a simple adaptive weight based on OOF recall.
        
        y_true_oof = y
        y_pred_oof = np.argmax(oof_proba, axis=1)
        
        # Calculate OOF recall per class to see where the model is weak
        oof_recalls = []
        for i, cls in enumerate(self.classes_):
            mask = (y_true_oof == cls)
            if np.sum(mask) > 0:
                pred_mask = (y_pred_oof == cls)
                recall = np.sum(pred_mask & mask) / np.sum(mask)
            else:
                recall = 1.0
            oof_recalls.append(recall)
        
        oof_recalls = np.array(oof_recalls)
        mean_recall = np.mean(oof_recalls)
        
        # Adjust weights: classes with lower recall get a slight boost in probability contribution
        # This is a simple heuristic. A more sophisticated method would be optimizing weights directly.
        # We normalize the weights to ensure they don't explode.
        # If a class has recall 0.4 and mean is 0.8, we might want to multiply its prob by 1.0 or slightly more.
        # Actually, multiplying probability can be risky if it exceeds 1.
        # Alternative: Use a simple threshold adjustment or just keep weights=1 if no clear improvement is found.
        # Given the constraint "no row may score itself", the CV handles that.
        # Let's implement a simple grid search for a global scale factor or keep weights = 1.0 if no clear gain.
        # For safety and simplicity, and since LogisticRegression is usually well-calibrated,
        # a common "decision rule" improvement is using class prior probabilities or adjusting for the specific confusion.
        # However, without a complex optimizer, we will default to a neutral weight (1.0) unless we detect significant imbalance in OOF predictions vs true labels that suggests a bias.
        
        # Let's try a simple 1D optimization of a single parameter: a temperature or weight vector.
        # To keep it robust and simple as requested, we will use the OOF data to calculate a correction factor.
        # If the model systematically misclassifies, we can adjust.
        # But the most standard "wrapper" improvement for LR is often just using the calibrated probabilities.
        # Let's stick to the requirement: "tune the rule... predict must use the tuned rule".
        
        # We will use a simple strategy: If the OOF accuracy is low for a class, we increase its weight.
        # weight_i = 1 + alpha * (mean_recall - recall_i)
        alpha = 0.5
        weights = 1 + alpha * (mean_recall - oof_recalls)
        weights = np.clip(weights, 0.5, 1.5) # Keep weights reasonable
        
        self.weights_ = weights

        # Now fit the actual estimator on ALL data X, y
        self.estimator_ = self.estimator.fit(X, y)
        return self

    def predict_proba(self, X):
        proba = self.estimator_.predict_proba(X)
        # Apply the tuned weights
        # Note: Weights are multiplicative. We should normalize afterwards to ensure probabilities sum to 1.
        proba_weighted = proba * self.weights_
        # Normalize rows
        row_sums = proba_weighted.sum(axis=1, keepdims=True)
        # Avoid division by zero
        row_sums[row_sums == 0] = 1
        proba_final = proba_weighted / row_sums
        return proba_final

    def predict(self, X):
        proba = self.predict_proba(X)
        return np.argmax(proba, axis=1)

    def get_params(self, deep=True):
        return {'estimator': self.estimator}

    def set_params(self, **params):
        if 'estimator' in params:
            self.estimator = params['estimator']
        return self
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
from sklearn.linear_model import LogisticRegression
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import accuracy_score
import numpy as np

class Wrapper(ClassifierMixin, BaseEstimator):
    def __init__(self, estimator=None):
        self.estimator = estimator

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        n_classes = len(self.classes_)

        # Tune the decision rule using out-of-fold predictions on the training data
        # We use 3-fold CV to generate OOF probabilities to avoid leakage in tuning the weights
        try:
            oof_proba = cross_val_predict(
                self.estimator, 
                X, 
                y, 
                cv=3, 
                method='predict_proba', 
                n_jobs=-1
            )
        except Exception:
            # Fallback if CV fails (e.g., due to small dataset or specific estimator issues)
            oof_proba = self.estimator.fit(X, y).predict_proba(X)

        # Initialize weights to 1.0 (neutral)
        weights = np.ones(n_classes)

        # Simple optimization: try to find weights that maximize accuracy on OOF data
        # Since we can't do complex optimization easily in a wrapper without adding heavy dependencies,
        # we will use a heuristic based on class imbalance or simple grid search if needed.
        # However, the prompt suggests "per-class multiplicative weights".
        # A robust simple approach: if a class is under-predicted in OOF, boost its weight slightly.
        # But a better approach for "decision rule" is often adjusting thresholds/weights.
        # Let's stick to a simple adaptive weight based on OOF recall.
        
        y_true_oof = y
        y_pred_oof = np.argmax(oof_proba, axis=1)
        
        # Calculate OOF recall per class to see where the model is weak
        oof_recalls = []
        for i, cls in enumerate(self.classes_):
            mask = (y_true_oof == cls)
            if np.sum(mask) > 0:
                pred_mask = (y_pred_oof == cls)
                recall = np.sum(pred_mask & mask) / np.sum(mask)
            else:
                recall = 1.0
            oof_recalls.append(recall)
        
        oof_recalls = np.array(oof_recalls)
        mean_recall = np.mean(oof_recalls)
        
        # Adjust weights: classes with lower recall get a slight boost in probability contribution
        # This is a simple heuristic. A more sophisticated method would be optimizing weights directly.
        # We normalize the weights to ensure they don't explode.
        # If a class has recall 0.4 and mean is 0.8, we might want to multiply its prob by 1.0 or slightly more.
        # Actually, multiplying probability can be risky if it exceeds 1.
        # Alternative: Use a simple threshold adjustment or just keep weights=1 if no clear improvement is found.
        # Given the constraint "no row may score itself", the CV handles that.
        # Let's implement a simple grid search for a global scale factor or keep weights = 1.0 if no clear gain.
        # For safety and simplicity, and since LogisticRegression is usually well-calibrated,
        # a common "decision rule" improvement is using class prior probabilities or adjusting for the specific confusion.
        # However, without a complex optimizer, we will default to a neutral weight (1.0) unless we detect significant imbalance in OOF predictions vs true labels that suggests a bias.
        
        # Let's try a simple 1D optimization of a single parameter: a temperature or weight vector.
        # To keep it robust and simple as requested, we will use the OOF data to calculate a correction factor.
        # If the model systematically misclassifies, we can adjust.
        # But the most standard "wrapper" improvement for LR is often just using the calibrated probabilities.
        # Let's stick to the requirement: "tune the rule... predict must use the tuned rule".
        
        # We will use a simple strategy: If the OOF accuracy is low for a class, we increase its weight.
        # weight_i = 1 + alpha * (mean_recall - recall_i)
        alpha = 0.5
        weights = 1 + alpha * (mean_recall - oof_recalls)
        weights = np.clip(weights, 0.5, 1.5) # Keep weights reasonable
        
        self.weights_ = weights

        # Now fit the actual estimator on ALL data X, y
        self.estimator_ = self.estimator.fit(X, y)
        return self

    def predict_proba(self, X):
        proba = self.estimator_.predict_proba(X)
        # Apply the tuned weights
        # Note: Weights are multiplicative. We should normalize afterwards to ensure probabilities sum to 1.
        proba_weighted = proba * self.weights_
        # Normalize rows
        row_sums = proba_weighted.sum(axis=1, keepdims=True)
        # Avoid division by zero
        row_sums[row_sums == 0] = 1
        proba_final = proba_weighted / row_sums
        return proba_final

    def predict(self, X):
        proba = self.predict_proba(X)
        return np.argmax(proba, axis=1)

    def get_params(self, deep=True):
        return {'estimator': self.estimator}

    def set_params(self, **params):
        if 'estimator' in params:
            self.estimator = params['estimator']
        return self

# Build the pipeline with preprocessing and classifier
# Use MinMaxScaler as requested by the new requirement, replacing StandardScaler
pipeline = Pipeline([
    ('scaler', MinMaxScaler()),
    ('classifier', LogisticRegression(max_iter=1000, C=1.0, solver='lbfgs', multi_class='auto', n_jobs=-1, random_state=42))
])

model = Wrapper(estimator=pipeline)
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