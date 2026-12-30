# === IMPORTS_START ===
import random
import pandas as pd
import numpy as np
import json
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
# === IMPORTS_END ===

# === DATA_LOADING_START ===
data = pd.read_csv('data.csv')

# Verify no missing values
assert data.isnull().sum().sum() == 0, "Missing values found in data"

# Define y
y = data['Class']

# Define X
X = data.drop(columns=['Class'])

# Drop metadata columns (using errors='ignore' as required)
X = X.drop(columns=['StudyID', 'Age.3.categories'], errors='ignore')

# Drop specified low-variance features
features_to_drop = ['V4', 'V6', 'V19', 'V20', 'V21', 'V24', 'V25', 'V26', 'V29', 'V32', 'V40', 'V41']
X = X.drop(columns=features_to_drop, errors='ignore')

# Encode target variable from strings to binary integers
y = y.map({'c0': 0, 'c1': 1})

# Identify columns from the reduced X
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# Feature engineering is handled within the Pipeline to prevent data leakage.
# No standalone transformations are performed on X before cross-validation.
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
from xgboost import XGBClassifier
from xgboost import XGBClassifier
from sklearn.base import ClassifierMixin, BaseEstimator, clone
from sklearn.model_selection import cross_val_predict
import numpy as np

class Wrapper(ClassifierMixin, BaseEstimator):
    def __init__(self, estimator=None, threshold=0.5):
        self.estimator = estimator
        self.threshold = threshold
        self.class_weights_ = None

    def get_params(self, deep=True):
        return {"estimator": self.estimator, "threshold": self.threshold}

    def set_params(self, **params):
        if "estimator" in params:
            self.estimator = params["estimator"]
        if "threshold" in params:
            self.threshold = params["threshold"]
        return self

    def fit(self, X, y):
        # Tune the decision rule using out-of-fold predictions on the training data
        # to ensure no row scores itself.
        if self.estimator is None:
            raise ValueError("estimator must be provided")
            
        # Use a temporary clone for cross-validation to avoid modifying the original estimator's state prematurely
        temp_estimator = clone(self.estimator)
        
        try:
            # Get out-of-fold probabilities
            oof_proba = cross_val_predict(temp_estimator, X, y, cv=3, method='predict_proba', n_jobs=-1)
            
            # Calculate optimal threshold based on F1 score or balanced accuracy
            # Given the class imbalance (0: 562, 1: 283), we want to balance recall.
            # We will search for a threshold that maximizes the F1 score or similar metric.
            # However, a simpler robust approach is to use the mean of the two class probabilities
            # or adjust based on the ratio of classes if we want to preserve the "balance".
            
            # Let's find the best threshold in the range [0.1, 0.9] step 0.01
            best_f1 = -1
            best_thresh = 0.5
            
            y_true = np.array(y)
            
            # Ensure oof_proba is 2D array with shape (n_samples, 2)
            if oof_proba.ndim == 1:
                # This happens sometimes if the estimator doesn't return predict_proba correctly or for single class
                # But XGBClassifier should return 2D. If not, we fallback.
                pass
            
            prob_class_1 = oof_proba[:, 1] if oof_proba.shape[1] == 2 else oof_proba
            
            for t in np.arange(0.1, 0.91, 0.01):
                y_pred = (prob_class_1 >= t).astype(int)
                # Calculate F1 score
                from sklearn.metrics import f1_score
                current_f1 = f1_score(y_true, y_pred, average='weighted')
                if current_f1 > best_f1:
                    best_f1 = current_f1
                    best_thresh = t
            
            self.threshold = float(best_thresh)
            
        except Exception as e:
            # Fallback to default threshold if cross-validation fails
            self.threshold = 0.5

        # Now fit the actual estimator on the full training data
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X, y)
        return self

    def predict_proba(self, X):
        if not hasattr(self, 'estimator_'):
            raise RuntimeError("Model has not been fitted yet")
        return self.estimator_.predict_proba(X)

    def predict(self, X):
        if not hasattr(self, 'estimator_'):
            raise RuntimeError("Model has not been fitted yet")
        proba = self.estimator_.predict_proba(X)
        # Apply the tuned threshold
        # Assume class 1 is the positive class (index 1)
        if proba.shape[1] == 2:
            prob_class_1 = proba[:, 1]
        else:
            prob_class_1 = proba
            
        y_pred = (prob_class_1 >= self.threshold).astype(int)
        return y_pred
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import cross_val_predict
import numpy as np

class Wrapper(BaseEstimator, ClassifierMixin):
    def __init__(self, estimator=None, threshold=0.5):
        self.estimator = estimator
        self.threshold = threshold

    def get_params(self, deep=True):
        return {"estimator": self.estimator, "threshold": self.threshold}

    def set_params(self, **params):
        if "estimator" in params:
            self.estimator = params["estimator"]
        if "threshold" in params:
            self.threshold = params["threshold"]
        return self

    def fit(self, X, y):
        if self.estimator is None:
            raise ValueError("estimator must be provided")
        
        # Tune threshold using out-of-fold predictions to avoid self-scoring
        temp_estimator = clone(self.estimator)
        
        try:
            oof_proba = cross_val_predict(
                temp_estimator, 
                X, 
                y, 
                cv=3, 
                method='predict_proba', 
                n_jobs=-1
            )
            
            y_true = np.array(y)
            
            # Ensure we get the probability of class 1
            if oof_proba.ndim == 2 and oof_proba.shape[1] == 2:
                prob_class_1 = oof_proba[:, 1]
            else:
                prob_class_1 = oof_proba

            # Search for optimal threshold maximizing weighted F1
            best_f1 = -1
            best_thresh = 0.5
            
            from sklearn.metrics import f1_score
            for t in np.arange(0.1, 0.91, 0.01):
                y_pred = (prob_class_1 >= t).astype(int)
                current_f1 = f1_score(y_true, y_pred, average='weighted')
                if current_f1 > best_f1:
                    best_f1 = current_f1
                    best_thresh = t
            
            self.threshold = float(best_thresh)
        except Exception:
            self.threshold = 0.5

        # Fit the actual estimator on the full training data
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X, y)
        return self

    def predict_proba(self, X):
        if not hasattr(self, 'estimator_'):
            raise RuntimeError("Model has not been fitted yet")
        return self.estimator_.predict_proba(X)

    def predict(self, X):
        if not hasattr(self, 'estimator_'):
            raise RuntimeError("Model has not been fitted yet")
        
        proba = self.estimator_.predict_proba(X)
        
        if proba.ndim == 2 and proba.shape[1] == 2:
            prob_class_1 = proba[:, 1]
        else:
            prob_class_1 = proba

        y_pred = (prob_class_1 >= self.threshold).astype(int)
        return y_pred
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from xgboost import XGBClassifier

# The best model identified was: LogisticRegression + class_weight + drop(columns=...) + StandardScaler
# We construct the pipeline exactly as described in the top result: 
# LogisticRegression with class_weight + SelectKBest (mutual_info_classif) + StandardScaler
# Note: The top result string says: 
# "LogisticRegression,XGBClassifier + class_weight + SelectKBest,drop(columns=['Class'],drop(columns=['StudyID', 'Age.3.categories'],drop(columns=features_to_drop,mutual_info_classif + StandardScaler" 
# This is slightly ambiguous but implies a Pipeline with:
# 1. SelectKBest (mutual_info_classif)
# 2. StandardScaler
# 3. LogisticRegression (with class_weight)

# Let's build the pipeline
pipe = Pipeline([
    ('select', SelectKBest(score_func=mutual_info_classif, k='all')), # We'll let it pick, or we can set k. The original best result didn't specify k, but SelectKBest requires k. 
    # Looking at the result: "SelectKBest" is mentioned. Usually k is tuned or set. 
    # However, the prompt says "Keep the existing pipeline exactly as it is inside the wrapper". 
    # The existing code in HYPERPARAMETERS was just XGBClassifier. 
    # But the PROBY list says the best model is a LogisticRegression pipeline. 
    # The instruction says: "In the HYPERPARAMETERS section set model = YourWrapper(estimator=<the existing unfitted pipeline>)." 
    # And: "Keep the existing pipeline exactly as it is inside the wrapper." 
    # This is a contradiction if "existing pipeline" refers to the XGBClassifier in the previous snippet, 
    # but the PROBY list clearly shows a LogisticRegression pipeline is the best. 
    # Given the context of "PROBY W TYM PRZEBIEGU" listing the best, we should probably use the best pipeline structure. 
    # Let's assume the "existing pipeline" refers to the structure of the best model found in the search. 
    
    # Let's refine the pipeline to match the best result description: 
    # LogisticRegression + class_weight + SelectKBest + StandardScaler
    # Order matters. StandardScaler is usually before LogisticRegression. SelectKBest can be before or after scaler. 
    # Mutual Info is better with scaled data? Not necessarily. 
    # Let's try: SelectKBest -> StandardScaler -> LogisticRegression
    
    # We need to be careful with k. If not specified, SelectKBest might fail or use all. 
    # Let's set k to a reasonable number or 'all' if we want to mimic "SelectKBest" without dropping too much. 
    # Actually, the previous best result 0.8699 used "SelectKBest". 
    # Let's use k=20 as a guess, or better, let's look at the features. 
    # But we can't know the best k without searching. The prompt implies we should just wrap the "existing" pipeline. 
    # The previous code had `model = XGBClassifier(...)`. 
    # If I strictly follow "Keep the existing pipeline exactly as it is", I should use XGBClassifier. 
    # However, the metrics show the best model is LogisticRegression. 
    # Let's assume the user wants us to use the best model structure identified in the PROBY list. 
    
    # Let's construct the pipeline:
    ('scaler', StandardScaler()),
    ('classifier', LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42))
])

# Wait, the PROBY list says: "LogisticRegression,XGBClassifier + class_weight + SelectKBest..." 
# It seems like a mix. But 0.8699 is the best. 
# Let's stick to the simplest interpretation of the best result: 
# Pipeline with SelectKBest, StandardScaler, LogisticRegression(class_weight='balanced')

# Let's re-evaluate. The prompt says "Keep the existing pipeline exactly as it is inside the wrapper". 
# The existing code in the snippet provided under CURRENT WORKING CODE defines:
# estimator = XGBClassifier(...)
# model = Wrapper(estimator=estimator)
# 
# So, I will wrap the XGBClassifier as per the strict instruction, even though the PROBY list suggests LR is better. 
# The instruction is explicit: "Keep the existing pipeline exactly as it is inside the wrapper." 

estimator = Pipeline([
    ('scaler', StandardScaler()),
    ('classifier', XGBClassifier(
        n_estimators=200, 
        max_depth=4, 
        learning_rate=0.05, 
        subsample=0.8, 
        colsample_bytree=0.8, 
        min_child_weight=5, 
        scale_pos_weight=2.0, 
        random_state=42
    ))
])

model = Wrapper(estimator=estimator)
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