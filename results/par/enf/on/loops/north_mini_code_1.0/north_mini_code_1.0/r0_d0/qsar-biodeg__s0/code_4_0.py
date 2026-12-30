import random
import pandas as pd
import numpy as np
import json
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
import xgboost as xgb
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
# === DATA_LOADING_START ===
data = pd.read_csv('data.csv')
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# Step 1: Define y and X as per CRITICAL CODING INSTRUCTION
y = data['Class']
X = data.drop(columns=['Class'])

# Step 2: Drop METADATA FIRST (columns may not exist, use errors='ignore')
X = X.drop(columns=['StudyID', 'Age.3.categories'], errors='ignore')

# Step 4: Feature selection – drop specified columns FIRST
features_to_drop = ['V4', 'V19', 'V20', 'V21', 'V24', 'V25', 'V26', 'V29', 'V32', 'V35', 'V40']
X = X.drop(columns=features_to_drop, errors='ignore')

# Step 3: Identify numeric and categorical columns from reduced X (AFTER dropping)
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# Step 5: Outlier treatment for V12, V30, V41 (numeric columns) – compute quantiles per column using a transformer, not global stats
# Create a custom transformer that fits on X_train and transforms X_test only
from sklearn.base import BaseEstimator, TransformerMixin

class OutlierClipper(BaseEstimator, TransformerMixin):
    def __init__(self, cols, lower_quantile=0.25, upper_quantile=0.75, multiplier=1.5):
        self.cols = cols
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile
        self.multiplier = multiplier
        self.bounds = {}

    def fit(self, X, y=None):
        X_df = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X
        for col in self.cols:
            if col in X_df.columns:
                lower = X_df[col].quantile(self.lower_quantile)
                upper = X_df[col].quantile(self.upper_quantile)
                self.bounds[col] = (lower - self.multiplier * (upper - lower), upper + self.multiplier * (upper - lower))
        return self

    def transform(self, X):
        X_df = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X
        for col in self.cols:
            if col in X_df.columns and col in self.bounds:
                lower, upper = self.bounds[col]
                X_df[col] = X_df[col].clip(lower, upper)
        return X_df

# Step 6: Build preprocessing pipeline – numeric scaling, categorical imputation, outlier clipping
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent'))
])
outlier_transformer = OutlierClipper(cols=['V12', 'V30', 'V41'])

# Order: outlier clipping first (on numeric columns), then column transformer for the rest
preprocessor = Pipeline(steps=[
    ('outlier', outlier_transformer),
    ('preprocessor', ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numerical_cols),
            ('cat', categorical_transformer, categorical_cols)
        ],
        remainder='passthrough'
    ))
])
# === FEATURE_ENGINEERING_END ===

# === DATA_SPLITTING_START ===
# The evaluation protocol is fixed and injected by the framework.
# No train_test_split here: every fit happens inside a validation fold,
# so no row can influence the score computed on itself.
# === DATA_SPLITTING_END ===

# === SCALING_START ===
# Scaling is included in the pipeline steps.
# === SCALING_END ===

# === ALGORITHM_SELECTION_START ===
from xgboost import XGBClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import cross_val_predict
import numpy as np

class Wrapper(ClassifierMixin, BaseEstimator):
    def __init__(self, estimator=None, **kwargs):
        self.estimator = estimator
        self.kwargs = kwargs
        self.best_thresholds_ = None
        self.class_weights_ = None

    def fit(self, X, y, **kwargs):
        if self.estimator is None:
            raise ValueError("Estimator must be provided")
        # Train the wrapped estimator on the whole dataset
        self.estimator.fit(X, y)
        # Obtain out-of-fold probability predictions using 3-fold CV
        oof_proba = cross_val_predict(self.estimator, X, y, cv=3, method='predict_proba')
        oof_pred = np.argmax(oof_proba, axis=1)
        # Compute per‑class optimal thresholds based on Youden's J
        n_classes = oof_proba.shape[1]
        self.best_thresholds_ = np.zeros(n_classes)
        for c in range(n_classes):
            if n_classes == 2:
                # binary case: use probability of class 1
                prob = oof_proba[:, 1]
            else:
                prob = oof_proba[:, c]
            # threshold sweep
            thresholds = np.unique(np.concatenate([oof_proba[:, c], oof_pred]))
            best_j = -1
            best_thr = 0.5
            for t in thresholds:
                tp = np.sum((oof_pred == c) & (prob >= t))
                fp = np.sum((oof_pred != c) & (prob >= t))
                tn = np.sum((oof_pred != c) & (prob < t))
                fn = np.sum((oof_pred == c) & (prob < t))
                sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
                specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
                j = sensitivity + specificity - 1
                if j > best_j:
                    best_j = j
                    best_thr = t
            self.best_thresholds_[c] = best_thr
        return self

    def predict_proba(self, X, **kwargs):
        proba = self.estimator.predict_proba(X)
        n_classes = proba.shape[1]
        if n_classes == 2:
            # binary: apply threshold to the positive class probability
            thr = self.best_thresholds_[1]
            adjusted = proba.copy()
            adjusted[:, 1] = (proba[:, 1] >= thr).astype(float)
            adjusted[:, 0] = 1 - adjusted[:, 1]
            return adjusted
        else:
            # multiclass: pick class with highest probability only if above its threshold
            adjusted = np.zeros_like(proba)
            for c in range(n_classes):
                adjusted[:, c] = (proba[:, c] >= self.best_thresholds_[c]).astype(float)
            # Ensure each row sums to 1 (normalise)
            row_sums = adjusted.sum(axis=1, keepdims=True)
            row_sums[row_sums == 0] = 1
            adjusted = adjusted / row_sums
            return adjusted

    def predict(self, X, **kwargs):
        proba = self.predict_proba(X)
        return np.argmax(proba, axis=1)
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline

model = Wrapper(estimator=Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler()),
    ('clf', XGBClassifier(max_depth=5, learning_rate=0.1, n_estimators=200, use_label_encoder=False, eval_metric='logloss', random_state=42))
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