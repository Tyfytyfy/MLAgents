import random
import numpy as np
import pandas as pd
import json
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import confusion_matrix

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# === DATA_LOADING_START ===
data = pd.read_csv('data.csv')

# Identify the target column
target_col = None
if 'Class' in data.columns:
    target_col = 'Class'
elif 'class' in data.columns:
    target_col = 'class'
else:
    possible_targets = ['Outcome', 'Label', 'Target', 'y', 'target']
    for col in possible_targets:
        if col in data.columns:
            target_col = col
            break
    if target_col is None:
        target_col = 'Class' if 'Class' in data.columns else data.columns[-1]

# Extract target variable BEFORE dropping any columns
y = data[target_col].copy()

# Drop the target column from the feature dataframe
X = data.drop(columns=[target_col], errors='ignore')

# Drop other metadata columns that are not the target
metadata_cols = ['StudyID', 'ID', 'Subject', 'PatientID', 'Age', 'Gender', 'Sex', 'Outcome', 'Label', 'Target', 'y', 'target']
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

# Impute NaN values in X to prevent downstream errors
X = X.fillna(X.median(numeric_only=True) if X.select_dtypes(include=['number']).shape[1] > 0 else 0)
for col in X.columns:
    if X[col].dtype == 'object':
        X[col] = X[col].fillna(X[col].mode()[0] if not X[col].mode().empty else 'Unknown')
    else:
        X[col] = X[col].fillna(0)

assert X.isnull().sum().sum() == 0, "There are still NaN values in X after imputation"

# === FEATURE_ENGINEERING_START ===
# Identify categorical columns
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()

# Manually encode categorical columns to numeric to avoid ColumnTransformer issues
for col in categorical_cols:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col].astype(str))

# After encoding, all columns should be numeric
numerical_cols = X.columns.tolist()
categorical_cols = []  # No categorical columns left after manual encoding

# === FEATURE_ENGINEERING_END ===

# === DATA_SPLITTING_START ===
# The evaluation protocol is fixed and injected by the framework.
# No train_test_split here: every fit happens inside a validation fold,
# so no row can influence the score computed on itself.
# === DATA_SPLITTING_END ===

# === SCALING_START ===
# Scaling is not strictly necessary for RandomForest
# === SCALING_END ===

# === ALGORITHM_SELECTION_START ===
from sklearn.base import BaseEstimator, ClassifierMixin, clone

class DecisionRuleWrapper(BaseEstimator, ClassifierMixin):
    def __init__(self, estimator=None, n_folds=3, seed=42):
        self.estimator = estimator
        self.n_folds = n_folds
        self.seed = seed
        self.weights_ = None
        self.classes_ = None
    
    def get_params(self, deep=True):
        return {"estimator": self.estimator, "n_folds": self.n_folds, "seed": self.seed}
    
    def set_params(self, **params):
        for key, value in params.items():
            setattr(self, key, value)
        return self
    
    def fit(self, X, y):
        # Fit the estimator first
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X, y)
        
        # Store classes
        self.classes_ = self.estimator_.classes_
        
        # Tune the decision rule using out-of-fold predictions
        try:
            oof_proba = cross_val_predict(
                clone(self.estimator), 
                X, y, 
                cv=self.n_folds, 
                method="predict_proba",
                n_jobs=-1
            )
        except Exception:
            # Fallback: use uniform weights
            self.weights_ = np.ones(len(self.classes_))
            return self

        # Compute base predictions
        base_preds = np.argmax(oof_proba, axis=1)
        
        # Compute error rate per class
        cm = confusion_matrix(y, base_preds, labels=self.classes_)
        row_sums = cm.sum(axis=1, keepdims=True)
        recall = cm / row_sums
        
        # Set weights inversely proportional to error rate
        error_rates = 1 - recall.flatten()
        error_rates = np.maximum(error_rates, 1e-5)
        class_weights = 1 / error_rates
        
        # Ensure weights shape matches number of classes
        if len(class_weights) != len(self.classes_):
            self.weights_ = np.ones(len(self.classes_))
        else:
            self.weights_ = class_weights
        
        return self

    def predict_proba(self, X):
        proba = self.estimator_.predict_proba(X)
        if self.weights_ is not None:
            # Ensure weights shape matches proba shape
            if len(self.weights_) != proba.shape[1]:
                # Fallback to uniform weights if mismatch
                weighted_proba = proba
            else:
                weighted_proba = proba * self.weights_
                weighted_proba = weighted_proba / weighted_proba.sum(axis=1, keepdims=True)
            return weighted_proba
        return proba

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
base_pipeline = RandomForestClassifier(
    n_estimators=200, 
    max_depth=None, 
    min_samples_split=5, 
    min_samples_leaf=2, 
    n_jobs=-1, 
    random_state=42, 
    class_weight='balanced'
)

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