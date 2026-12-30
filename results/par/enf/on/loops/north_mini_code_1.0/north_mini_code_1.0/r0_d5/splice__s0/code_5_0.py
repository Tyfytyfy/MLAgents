# === IMPORTS_START ===
import random
import pandas as pd
import numpy as np
import json
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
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
# Load dataset (assuming file is named 'data.csv')
data = pd.read_csv('data.csv')
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# Define target and features
y = data['Class']
X = data.drop(columns=['Class'])

# Drop metadata columns if they exist (errors='ignore' as required)
metadata_cols = ['StudyID', 'Age.3.categories']
X = X.drop(columns=metadata_cols, errors='ignore')

# Identify column types on the reduced X (after dropping metadata)
# We must ensure that we operate on the raw X before any transformation
# as per the CRITICAL CODING INSTRUCTION for data flow.
# After dropping metadata, we have only categorical columns (object type).
# We will build a ColumnTransformer that does:
# 1. SimpleImputer for any missing values (though the dataset says no missing values, we include for safety)
# 2. OneHotEncoder for all categorical columns, preserving all categories.
# No scaling for tree-based models, but we will include a StandardScaler only for LogisticRegression.
# However, we need to decide which model to use. According to the recommendations,
# we should choose RandomForestClassifier as it yields higher accuracy (0.9580) and is robust.
# We'll implement the pipeline with SMOTE inside for class imbalance handling.
# But note: The CRITICAL PIPELINE RULE says resampling must be inside an imblearn Pipeline.
# Also, we must not drop rows or classes.

# First, identify categorical columns (object or category) from X (raw, before any transformation)
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
# There are no numeric columns initially, so numerical_cols is empty.

# Create a preprocessor that imputes and one-hot encodes categorical columns
preprocessor = ColumnTransformer(
    transformers=[
        ('cat', Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ]), categorical_cols)
    ],
    remainder='drop'  # drop any other columns (none expected)
)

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
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import cross_val_predict
from sklearn.utils import clone
import numpy as np

class Wrapper(ClassifierMixin, BaseEstimator):
    def __init__(self, estimator=None, random_state=None):
        self.estimator = estimator
        self.random_state = random_state

    def fit(self, X, y):
        # Store the estimator
        self.estimator_ = self.estimator
        # Use cross_val_predict to get out-of-fold predictions (probabilities) without data leakage
        # We use 3 folds as specified
        self.oof_proba_ = cross_val_predict(
            self.estimator, X, y, cv=3, method='predict_proba'
        )
        # Determine optimal decision rule based on out-of-fold probabilities
        # For simplicity, we use per-class thresholds derived from the out-of-fold predictions
        # Compute class priors from y
        self.classes_ = self.estimator.classes_
        n_classes = len(self.classes_)
        # Compute class weights based on support to adjust thresholds
        class_counts = np.bincount(y, minlength=n_classes)
        self.class_weights_ = class_counts / class_counts.sum()
        # Use the average probability per class as a threshold (e.g., 0.5)
        # Adjust thresholds by class weight: higher weight -> lower threshold
        self.thresholds_ = 0.5 - (self.class_weights_ - 0.5) * 0.2
        # Fit the estimator on the entire dataset (clone to avoid refitting the same object)
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X, y)
        return self

    def predict_proba(self, X):
        # Get raw probabilities from the estimator
        proba = self.estimator_.predict_proba(X)
        # Apply adjusted thresholds to get binary decisions per class (one-vs-rest)
        adjusted_proba = np.zeros_like(proba)
        for i in range(len(self.classes_)):
            adjusted_proba[:, i] = (proba[:, i] >= self.thresholds_[i]).astype(float)
        # Ensure each sample is assigned to exactly one class (argmax)
        # If multiple classes exceed threshold, choose the one with highest probability
        # If none exceed threshold, fallback to argmax of original probabilities
        for idx in range(len(X)):
            exceeding = np.where(adjusted_proba[idx] > 0)[0]
            if len(exceeding) == 1:
                # Keep the single assignment
                pass
            else:
                # Reassign using original probabilities
                adjusted_proba[idx] = 0.0
                adjusted_proba[idx][np.argmax(proba[idx])] = 1.0
        return adjusted_proba

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
from sklearn.ensemble import RandomForestClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
import random
import numpy as np

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# Load dataset (assuming file is named 'data.csv')
import pandas as pd
data = pd.read_csv('data.csv')

# Define target and features
y = data['Class']
X = data.drop(columns=['Class'])

# Drop metadata columns if they exist
metadata_cols = ['StudyID', 'Age.3.categories']
X = X.drop(columns=metadata_cols, errors='ignore')

# Identify categorical columns
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# Create a preprocessor that imputes and one-hot encodes categorical columns
preprocessor = ColumnTransformer(
    transformers=[
        ('cat', Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ]), categorical_cols)
    ],
    remainder='drop'
)

# Build the final model pipeline with preprocessor, SMOTE, and RandomForestClassifier
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

pipeline = ImbPipeline(steps=[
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

# Set model = Wrapper(estimator=<the existing unfitted pipeline>)
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import cross_val_predict
from sklearn.utils import clone
import numpy as np

class Wrapper(ClassifierMixin, BaseEstimator):
    def __init__(self, estimator=None, random_state=None):
        self.estimator = estimator
        self.random_state = random_state

    def fit(self, X, y):
        # Store the estimator
        self.estimator_ = self.estimator
        # Use cross_val_predict to get out-of-fold predictions (probabilities) without data leakage
        # We use 3 folds as specified
        self.oof_proba_ = cross_val_predict(
            self.estimator, X, y, cv=3, method='predict_proba'
        )
        # Determine optimal decision rule based on out-of-fold probabilities
        # For simplicity, we use per-class thresholds derived from the out-of-fold predictions
        # Compute class priors from y
        self.classes_ = self.estimator.classes_
        n_classes = len(self.classes_)
        # Compute class weights based on support to adjust thresholds
        class_counts = np.bincount(y, minlength=n_classes)
        self.class_weights_ = class_counts / class_counts.sum()
        # Use the average probability per class as a threshold (e.g., 0.5)
        # Adjust thresholds by class weight: higher weight -> lower threshold
        self.thresholds_ = 0.5 - (self.class_weights_ - 0.5) * 0.2
        # Fit the estimator on the entire dataset (clone to avoid refitting the same object)
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X, y)
        return self

    def predict_proba(self, X):
        # Get raw probabilities from the estimator
        proba = self.estimator_.predict_proba(X)
        # Apply adjusted thresholds to get binary decisions per class (one-vs-rest)
        adjusted_proba = np.zeros_like(proba)
        for i in range(len(self.classes_)):
            adjusted_proba[:, i] = (proba[:, i] >= self.thresholds_[i]).astype(float)
        # Ensure each sample is assigned to exactly one class (argmax)
        # If multiple classes exceed threshold, choose the one with highest probability
        # If none exceed threshold, fallback to argmax of original probabilities
        for idx in range(len(X)):
            exceeding = np.where(adjusted_proba[idx] > 0)[0]
            if len(exceeding) == 1:
                # Keep the single assignment
                pass
            else:
                # Reassign using original probabilities
                adjusted_proba[idx] = 0.0
                adjusted_proba[idx][np.argmax(proba[idx])] = 1.0
        return adjusted_proba

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]

model = Wrapper(estimator=pipeline, random_state=RANDOM_SEED)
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