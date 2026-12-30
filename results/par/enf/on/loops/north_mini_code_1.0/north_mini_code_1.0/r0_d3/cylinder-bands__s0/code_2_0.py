import random
import numpy as np
import pandas as pd
import json
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# === IMPORTS_START ===
import random
import numpy as np
import pandas as pd
import json
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
# === IMPORTS_END ===

# === DATA_LOADING_START ===
# Load data, ensure it exists and is readable
try:
    data = pd.read_csv('data.csv')
except Exception as e:
    raise RuntimeError(f"Failed to load data.csv: {e}")

# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# 1. Target cleanup: drop rows where band_type is NaN
# pandas dropna does not have 'errors' parameter; simply dropna without errors
if 'band_type' in data.columns:
    data = data.dropna(subset=['band_type'])
else:
    raise ValueError("Target column 'band_type' not found in dataset")

# 2. Define y and X
y = data['band_type']
X = data.drop(columns=['band_type'], errors='ignore')

# 3. Drop metadata columns as per rule (example columns, adjust as needed)
metadata_cols = ['StudyID', 'Age.3.categories']  # placeholder, replace with actual if any
X = X.drop(columns=metadata_cols, errors='ignore')
if 'band_type' in data.columns:
    data = data.drop(columns=metadata_cols, errors='ignore')

# 4. Identify column types after dropping
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# 5. Prepare preprocessing pipelines for numeric and categorical features
numeric_transformer = Pipeline(steps=[
    ('imputer', KNNImputer(n_neighbors=5)),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numerical_cols),
        ('cat', categorical_transformer, categorical_cols)
    ])

# === FEATURE_ENGINEERING_END ===

# === DATA_SPLITTING_START ===
# The evaluation protocol is fixed and injected by the framework.
# No train_test_split here: every fit happens inside a validation fold,
# so no row can influence the score computed on itself.
# === DATA_SPLITTING_END ===

# === SCALING_START ===
# Scaling is handled inside numeric_transformer step of preprocessor
# === SCALING_END ===

# === ALGORITHM_SELECTION_START ===
from sklearn.ensemble import RandomForestClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import cross_val_predict, StratifiedKFold
import numpy as np

class Wrapper(ClassifierMixin, BaseEstimator):
    """Wraps an estimator to apply a decision rule derived from out-of-fold probabilities.

    The rule is tuned on out-of-fold predictions obtained via 3-fold cross-validation on the training data.
    It uses per-class optimal thresholds determined by maximizing the Youden's J statistic on the
    out-of-fold probabilities.
    """

    def __init__(self, estimator=None):
        self.estimator_ = estimator
        # Hyperparameters for the decision rule tuning
        self.thresholds_ = None
        self.class_labels_ = None

    def fit(self, X, y):
        # Fit the underlying estimator on the entire dataset (no preprocessing wrapper)
        if self.estimator_ is None:
            raise ValueError("estimator must be provided")
        self.estimator_.fit(X, y)

        # Determine class labels
        self.class_labels_ = np.unique(y)
        n_classes = len(self.class_labels_)

        # Obtain out-of-fold probabilities using 3-fold cross-validation (no data leakage)
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        oof_proba = np.zeros((len(y), n_classes))
        for train_idx, test_idx in cv.split(X, y):
            X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
            X_test = X.iloc[test_idx]
            # Use a fresh clone of the estimator for each fold to avoid state leakage
            fold_estimator = self.estimator_
            fold_estimator.fit(X_train, y_train)
            oof_proba[test_idx] = fold_estimator.predict_proba(X_test)

        # Compute optimal thresholds per class based on Youden's J statistic
        self.thresholds_ = []
        for class_idx in range(n_classes):
            # For binary classification, use class 1 probability; for multiclass, treat one-vs-rest
            if n_classes == 2:
                prob = oof_proba[:, 1]
            else:
                # One-vs-rest: probability of current class vs rest
                prob = oof_proba[:, class_idx]
            # True labels for current class (binary)
            t = (y == self.class_labels_[class_idx]).astype(int)
            # Sort thresholds from max probability to min
            thresholds = np.sort(prob)[::-1]
            best_j = -1
            best_thresh = 0.5
            for thresh in thresholds:
                tp = np.sum((prob >= thresh) & (t == 1))
                fp = np.sum((prob >= thresh) & (t == 0))
                tn = np.sum((prob < thresh) & (t == 0))
                fn = np.sum((prob < thresh) & (t == 1))
                sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
                specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
                j = sensitivity + specificity - 1
                if j > best_j:
                    best_j = j
                    best_thresh = thresh
            self.thresholds_.append(best_thresh)
        return self

    def predict_proba(self, X):
        # Get raw probabilities from the underlying estimator
        proba = self.estimator_.predict_proba(X)
        n_classes = proba.shape[1]
        # Apply per-class thresholds to adjust probabilities
        adjusted_proba = proba.copy()
        for class_idx in range(n_classes):
            thresh = self.thresholds_[class_idx]
            if n_classes == 2:
                # For binary, we keep probability as is; thresholds are applied in predict()
                pass
            else:
                # Shift probability towards zero if below threshold, towards one if above
                adjusted_proba[:, class_idx] = np.where(
                    proba[:, class_idx] >= thresh,
                    0.5 + 0.5 * (proba[:, class_idx] - thresh) / (1 - thresh + 1e-12),
                    0.5 * proba[:, class_idx] / (thresh + 1e-12)
                )
        # Renormalize to ensure rows sum to 1
        adjusted_proba = adjusted_proba / adjusted_proba.sum(axis=1, keepdims=True)
        return adjusted_proba

    def predict(self, X):
        proba = self.predict_proba(X)
        n_classes = proba.shape[1]
        if n_classes == 2:
            # Binary classification: choose class with probability >= threshold
            thresh = self.thresholds_[1]
            preds = np.where(proba[:, 1] >= thresh, self.class_labels_[1], self.class_labels_[0])
        else:
            # Multiclass: choose class with probability >= its threshold
            preds = []
            for i in range(n_classes):
                thresh = self.thresholds_[i]
                preds.append(np.where(proba[:, i] >= thresh, self.class_labels_[i], None))
            # For each sample, pick the class with highest adjusted probability among those meeting thresholds
            preds_matrix = np.array(preds).T  # shape (n_samples, n_classes)
            final_preds = []
            for row in preds_matrix:
                valid = row[row != np.array(self.class_labels_)][row != None]
                if len(valid) == 0:
                    # Fallback to argmax if no threshold met
                    final_preds.append(self.class_labels_[np.argmax(proba[row_i])])
                else:
                    # Among valid classes, pick one with highest probability
                    idx = np.argmax([proba[row_i, np.where(self.class_labels_ == c)[0][0]] for c in valid])
                    final_preds.append(valid[idx])
            preds = np.array(final_preds)
        return preds
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
from sklearn.ensemble import RandomForestClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Define the wrapper class (see ALGORITHM_SELECTION section for details)
from your_module import Wrapper  # placeholder, actual import will be done in final script

# Build the underlying pipeline (identical to original)
numeric_transformer = Pipeline(steps=[
    ('imputer', KNNImputer(n_neighbors=5)),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numerical_cols),
        ('cat', categorical_transformer, categorical_cols)
    ])

# Create the base pipeline (unfitted)
base_pipeline = ImbPipeline(steps=[
    ('preprocessor', preprocessor),
    ('sampler', SMOTE(random_state=RANDOM_SEED)),
    ('classifier', RandomForestClassifier(n_estimators=200, random_state=RANDOM_SEED, class_weight='balanced', n_jobs=-1))
])

# Wrap it with the decision rule wrapper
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
if len(y) != 432 or _guard_counts != [180, 252]:
    raise RuntimeError(
        "ZMIANA ZADANIA: po wczytaniu danych jest " + str(len(y)) + " wierszy i liczności klas "
        + str(_guard_counts) + ", a dane wejściowe mają 432 wierszy i liczności [180, 252]. "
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
