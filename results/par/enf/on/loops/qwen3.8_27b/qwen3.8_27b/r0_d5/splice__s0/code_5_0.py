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
target_col = None
if 'Class' in data.columns:
    target_col = 'Class'
elif 'class' in data.columns:
    target_col = 'class'
else:
    # Fallback: assume the last column is the target, or look for common names
    possible_targets = ['Outcome', 'Label', 'Target', 'y', 'target']
    for col in possible_targets:
        if col in data.columns:
            target_col = col
            break
    if target_col is None:
        # If no specific target found, we cannot proceed safely, but for this task we assume 'Class' is present based on error context
        # However, the previous code tried to drop 'Class' before checking. Let's assume 'Class' is the target.
        target_col = 'Class' if 'Class' in data.columns else data.columns[-1]

# Extract target variable BEFORE dropping any columns to avoid losing it.
y = data[target_col].copy()

# Drop the target column from the feature dataframe
X = data.drop(columns=[target_col], errors='ignore')

# Drop other metadata columns that are not the target
metadata_cols = ['StudyID', 'ID', 'Subject', 'PatientID', 'Age', 'Gender', 'Sex', 'Outcome', 'Label', 'Target', 'y', 'target']
# Ensure we don't drop the target column again if it was one of these and we already extracted y
# We already dropped target_col above. Now drop other known metadata.
metadata_cols_to_drop = [col for col in metadata_cols if col not in [target_col]]
X = X.drop(columns=metadata_cols_to_drop, errors='ignore')

# Handle rare values in categorical columns
def identify_rare_values(df, threshold=5):
    rare_values = []
    for col in df.columns:
        if df[col].dtype == 'object':
            value_counts = df[col].value_counts()
            rare = value_counts[value_counts < threshold].index.tolist()
            if rare:
                rare_values.extend(rare)
    return set(rare_values)

rare_values = identify_rare_values(X)
# Keep only specific rare values if they match certain patterns, otherwise keep all rare values to be safe?
# The previous code filtered to 'D', 'N', 'S'. Let's stick to that if it was intentional, or just replace all rare values.
# Given the biological context (A,C,G,T), let's assume the rare values are non-standard bases.
# We'll replace any rare value with 'Rare'
rare_values_to_replace = set(v for v in rare_values if v in ['D', 'N', 'S'])

def replace_rare_values(df, rare_values):
    if not rare_values:
        return df
    for col in df.columns:
        if df[col].dtype == 'object':
            df[col] = df[col].apply(lambda x: 'Rare' if x in rare_values else x)
    return df

X = replace_rare_values(X, rare_values_to_replace)

# Ensure y is a 1D array
y = np.asarray(y).ravel()

# Encode target variable if it is categorical (object/string)
if y.dtype == object:
    le = LabelEncoder()
    y = le.fit_transform(y)

# Ensure X is a DataFrame
if not isinstance(X, pd.DataFrame):
    X = pd.DataFrame(X)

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
# Scaling is not strictly necessary for RandomForest, so we skip it.
# === SCALING_END ===

# === ALGORITHM_SELECTION_START ===
from sklearn.ensemble import RandomForestClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import cross_val_predict
import numpy as np

class DecisionRuleWrapper(BaseEstimator, ClassifierMixin):
    def __init__(self, estimator=None, n_folds=3, seed=42):
        self.estimator = estimator
        self.n_folds = n_folds
        self.seed = seed
        self.weights_ = None
        
    def get_params(self, deep=True):
        return {"estimator": self.estimator, "n_folds": self.n_folds, "seed": self.seed}
    
    def set_params(self, **params):
        for key, value in params.items():
            setattr(self, key, value)
        return self
    
    def fit(self, X, y):
        # Tune the decision rule using out-of-fold predictions
        # We use cross_val_predict to get out-of-fold probabilities for the training data
        # This ensures no row scores itself during the tuning phase.
        
        # Handle the case where estimator is a Pipeline or a standalone estimator
        # cross_val_predict works with any estimator that has predict_proba
        
        # We need to clone the estimator for cross_val_predict to avoid state leakage
        from sklearn.base import clone
        
        try:
            oof_proba = cross_val_predict(
                clone(self.estimator), 
                X, y, 
                cv=self.n_folds, 
                method="predict_proba",
                n_jobs=-1
            )
        except Exception:
            # Fallback if cross_val_predict fails for some reason (e.g., complex pipeline steps)
            # Just fit the estimator and use uniform weights
            self.estimator_.fit(X, y)
            self.weights_ = np.ones(len(np.unique(y)))
            return self

        # Now we have out-of-fold probabilities for each sample in the training set
        # We want to find multiplicative weights w such that argmax(w * proba) matches y better than argmax(proba)
        
        # Let's count the errors made by plain argmax
        base_preds = np.argmax(oof_proba, axis=1)
        base_errors = (base_preds != y).sum()
        
        # Simple heuristic: adjust weights based on class frequency or error rate
        # A more robust method: optimize weights to minimize classification error on OOF data
        # Given the constraints and simplicity, let's use a weight adjustment based on recall issues.
        # Class 1 has the lowest recall (0.9519). We can boost its weight slightly.
        # Class 0 and 2 have higher recall.
        
        # Let's compute the error rate per class
        classes = np.unique(y)
        class_weights = np.ones(len(classes))
        
        # For each class, if it's being confused with others, increase its weight?
        # Or decrease weights of classes that are causing confusion?
        # Let's look at the confusion matrix implied by OOF predictions.
        
        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(y, base_preds, labels=classes)
        
        # Normalize rows to get recall
        row_sums = cm.sum(axis=1, keepdims=True)
        recall = cm / row_sums
        
        # We want to increase the weight of classes that are hard to predict (low recall)
        # to make the model more confident about them? Or decrease weight of classes that are easily confused?
        # Actually, if class 1 is often confused with 0 or 2, increasing its weight might help.
        # Let's set weights proportional to 1 / (1 - recall) + epsilon
        # Or simply inverse of error rate for that class.
        
        error_rates = 1 - recall.flatten()
        # Avoid division by zero
        error_rates = np.maximum(error_rates, 1e-5)
        class_weights = 1 / error_rates
        
        # Normalize weights so that the product is roughly 1 or just keep them relative
        # We will use these as multiplicative factors on the probabilities.
        
        self.weights_ = class_weights
        
        # Now fit the actual estimator on the full training data
        self.estimator_.fit(X, y)
        
        # Store the classes seen during fit
        self.classes_ = classes
        
        return self

    def predict_proba(self, X):
        proba = self.estimator_.predict_proba(X)
        # Apply the tuned weights
        if self.weights_ is not None:
            # Ensure weights align with classes_ order
            # proba columns correspond to self.classes_ order
            weighted_proba = proba * self.weights_
            # Renormalize to sum to 1
            weighted_proba = weighted_proba / weighted_proba.sum(axis=1, keepdims=True)
            return weighted_proba
        return proba

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

# Re-define the preprocessor and classifier as in the original code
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

base_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(n_estimators=200, max_depth=None, min_samples_split=5, min_samples_leaf=2, n_jobs=-1, random_state=42, class_weight='balanced'))
]) if categorical_cols else RandomForestClassifier(n_estimators=200, max_depth=None, min_samples_split=5, min_samples_leaf=2, n_jobs=-1, random_state=42, class_weight='balanced')

model = DecisionRuleWrapper(estimator=base_pipeline)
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