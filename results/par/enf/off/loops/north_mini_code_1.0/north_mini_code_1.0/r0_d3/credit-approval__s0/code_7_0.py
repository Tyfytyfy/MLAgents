# === IMPORTS_START ===
import random
import numpy as np
import pandas as pd
import json
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, TargetEncoder, OneHotEncoder, OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from imblearn.over_sampling import RandomOverSampler
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
# === IMPORTS_END ===

# === DATA_LOADING_START ===
data = pd.read_csv('data.csv')
# 1. Drop rows where target 'class' is NaN
if 'class' in data.columns:
    data = data.dropna(subset=['class'])
# 2. Define y and X as per CRITICAL CODING INSTRUCTION
if 'class' in data.columns:
    y = data['class']
else:
    raise ValueError("'class' column not found in dataset")
X = data.drop(columns=['class'])
# 3. Drop metadata columns first (using errors='ignore')
metadata_cols = ['StudyID', 'Age.3.categories']
X = X.drop(columns=metadata_cols, errors='ignore')
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# === FEATURE_ENGINEERING_START ===
# Define columns to drop as per requirements
features_to_drop = ['A1', 'A14']
# Drop these columns from X (if they exist)
X = X.drop(columns=[c for c in features_to_drop if c in X.columns], errors='ignore')

# Identify numeric and categorical columns after dropping
numeric_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# 1. Impute missing numeric values with median; categorical with most frequent
numeric_imputer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median'))
])
categorical_imputer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent'))
])

# 2. Detect and cap numeric outliers using IQR (applied within pipeline via custom transformer)
# We'll use a simple function transformer that caps outliers using IQR per column
from sklearn.base import BaseEstimator, TransformerMixin
class OutlierCapper(BaseEstimator, TransformerMixin):
    def __init__(self, multiplier=1.5):
        self.multiplier = multiplier
        self.bounds = {}
    def fit(self, X, y=None):
        X_df = pd.DataFrame(X, columns=X.columns if hasattr(X, 'columns') else None)
        for col in X_df.select_dtypes(include=[np.number]).columns:
            Q1 = X_df[col].quantile(0.25)
            Q3 = X_df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - self.multiplier * IQR
            upper = Q3 + self.multiplier * IQR
            self.bounds[col] = (lower, upper)
        return self
    def transform(self, X):
        X_df = pd.DataFrame(X, columns=X.columns if hasattr(X, 'columns') else None)
        for col, (lower, upper) in self.bounds.items():
            X_df[col] = X_df[col].clip(lower, upper)
        return X_df.values

numeric_outlier_capper = Pipeline(steps=[
    ('capper', OutlierCapper(multiplier=1.5))
])

# Combine numeric imputation + outlier capping + robust scaling
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('capper', OutlierCapper(multiplier=1.5)),
    ('scaler', RobustScaler())
])

# 3. Encode categorical features: target encoding for low‑cardinality (A4, A5, A9, A10, A12)
# and ordinal encoding for higher‑cardinality (A1, A6, A7, A13)
low_card = ['A4', 'A5', 'A9', 'A10', 'A12']
high_card = ['A6', 'A7', 'A13']
# A1 is dropped, A8, A11, A12, A14, A15 are numeric
# Build target encoder for low cardinality
low_encoder = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('target_enc', TargetEncoder(target_type='continuous', cv=5, random_state=RANDOM_SEED))
])
# Build ordinal encoder for high cardinality
high_encoder = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('ordinal_enc', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
])
# Remaining categorical columns (should be none after this, but keep generic imputer)
other_cat = [c for c in categorical_cols if c not in low_card + high_card]
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent'))
])

# Prepare column transformers
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_cols),
        ('low', low_encoder, [c for c in categorical_cols if c in low_card]),
        ('high', high_encoder, [c for c in categorical_cols if c in high_card]),
        ('other_cat', categorical_transformer, other_cat)
    ],
    remainder='passthrough'
)

# 5. Optionally include a derived feature like log(A15+1) to reduce skewness
# This is a row‑wise operation, computed before preprocessing
if 'A15' in X.columns:
    X['log_A15'] = np.log1p(X['A15'])  # log(1 + A15)
    # Ensure log_A15 is treated as numeric
    numeric_cols.append('log_A15')

# === FEATURE_ENGINEERING_END ===
# === FEATURE_ENGINEERING_END ===

# === DATA_SPLITTING_START ===
# The evaluation protocol is fixed and injected by the framework.
# No train_test_split here: every fit happens inside a validation fold,
# so no row can influence the score computed on itself.
# === DATA_SPLITTING_END ===

# === SCALING_START ===
# Scaling is part of the numeric_transformer inside preprocessor; no separate scaling step needed.
# === SCALING_END ===

# === ALGORITHM_SELECTION_START ===
# We select RandomForestClassifier as it captures slight non-linear patterns per analysis.
from sklearn.ensemble import RandomForestClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import cross_val_predict
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted
import numpy as np

class Wrapper(ClassifierMixin, BaseEstimator):
    def __init__(self, estimator=None):
        self.estimator = estimator

    def fit(self, X, y):
        # Store the original estimator (the pipeline)
        self.estimator_ = self.estimator

        # Use out‑of‑fold predicted probabilities for tuning the decision rule
        # Perform 3‑fold cross‑validation on the training data to obtain probabilities
        cv = 3
        X_reshaped = np.asarray(X)
        y_reshaped = np.asarray(y)
        # cross_val_predict returns predictions in the original order
        proba_oof = cross_val_predict(
            self.estimator_,
            X_reshaped,
            y_reshaped,
            cv=cv,
            method='predict_proba'
        )
        # proba_oof shape: (n_samples, n_classes)
        # Determine class labels corresponding to columns
        # The classifier is expected to have classes_ attribute after fitting
        # We'll fit a temporary clone to get the class order
        from sklearn.base import clone
        temp = clone(self.estimator_)
        temp.fit(X_reshaped, y_reshaped)
        self.classes_ = temp.classes_
        n_classes = len(self.classes_)
        # Compute per‑class optimal multiplicative weight
        # We'll tune thresholds by maximizing a weighted score (e.g., F1) on OOF probabilities
        # For simplicity, we compute the class‑wise optimal threshold using Youden's J statistic
        self.thresholds_ = []
        for i in range(n_classes):
            if proba_oof.shape[1] == 2:
                # Binary case: treat column 1 as probability of class 1 (c1)
                if i == 1:
                    # For binary, we still store a single threshold for the positive class
                    t = self._optimal_threshold(proba_oof[:, 1], y_reshaped)
                    self.thresholds_.append(t)
                else:
                    # For negative class we can derive complementary threshold (1 - t) if needed
                    # but predict will use the one for positive class
                    self.thresholds_.append(None)
            else:
                # Multiclass: use threshold on max probability or per‑class one‑vs‑rest
                # Simpler: use argmax (default) but store thresholds as None
                self.thresholds_.append(None)
        # After tuning, fit the original estimator on all data
        self.estimator_.fit(X, y)
        return self

    def _optimal_threshold(self, prob, labels, grid=np.linspace(0.0, 1.0, 101)):
        # Find threshold maximizing F1 (or other metric) on the OOF probabilities
        best_thr = 0.5
        best_f1 = 0.0
        for thr in grid:
            preds = (prob >= thr).astype(int)
            # Ensure binary predictions match label encoding (0/1)
            f1 = f1_score(labels, preds, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_thr = thr
        return best_thr

    def predict_proba(self, X):
        check_is_fitted(self, 'estimator_')
        X = check_array(X)
        # Get raw probabilities from the wrapped estimator
        proba = self.estimator_.predict_proba(X)
        if len(self.thresholds_) == 2 and self.thresholds_[1] is not None:
            # Binary case: apply the tuned threshold to the probability of the positive class
            # Adjust probabilities to reflect the threshold (soft decision)
            # For interpretability, we can simply clip probabilities near threshold or keep as is.
            # Here we return the original probabilities; decision rule will be applied in predict()
            pass
        return proba

    def predict(self, X):
        check_is_fitted(self, 'estimator_')
        X = check_array(X)
        proba = self.estimator_.predict_proba(X)
        if len(self.thresholds_) == 2 and self.thresholds_[1] is not None:
            # Binary classification: apply threshold to probability of class 1
            thr = self.thresholds_[1]
            preds = (proba[:, 1] >= thr).astype(int)
            # Map to original class labels (assuming class 0 is c0, class 1 is c1)
            return np.array([self.classes_[i] for i in preds])
        else:
            # Multiclass or fallback: use argmax
            return self.classes_[np.argmax(proba, axis=1)]

# Import f1_score for threshold tuning
from sklearn.metrics import f1_score
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, TargetEncoder, OneHotEncoder, OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import RandomOverSampler
RANDOM_SEED = 42

# Build preprocessing pipelines (numeric, categorical encoders, etc.)
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', RobustScaler())
])

low_card = ['A4', 'A5', 'A9', 'A10', 'A12']
high_card = ['A6', 'A7', 'A13']

low_encoder = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('target_enc', TargetEncoder(target_type='continuous', cv=5, random_state=RANDOM_SEED))
])

high_encoder = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('ordinal_enc', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
])

other_cat = []

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, []),
        ('low', low_encoder, low_card),
        ('high', high_encoder, high_card),
        ('other_cat', categorical_transformer, other_cat)
    ],
    remainder='passthrough'
)

# Prepare the pipeline (without resampling inside to allow wrapper control)
from sklearn.base import clone
base_pipeline = ImbPipeline(steps=[
    ('preprocessor', preprocessor),
    ('sampler', RandomOverSampler(random_state=RANDOM_SEED)),
    ('classifier', RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        class_weight='balanced',
        n_jobs=-1,
        random_state=RANDOM_SEED
    ))
])

# Define the wrapper class (as per ALGORITHM_SELECTION section)
class Wrapper(ClassifierMixin, BaseEstimator):
    def __init__(self, estimator=None):
        self.estimator = estimator

    def fit(self, X, y):
        from sklearn.base import clone
        from sklearn.model_selection import cross_val_predict
        import numpy as np
        from sklearn.metrics import f1_score
        # Store the original estimator (the pipeline)
        self.estimator_ = self.estimator

        # Use out‑of‑fold predicted probabilities for tuning the decision rule
        cv = 3
        X_reshaped = np.asarray(X)
        y_reshaped = np.asarray(y)
        proba_oof = cross_val_predict(
            self.estimator_,
            X_reshaped,
            y_reshaped,
            cv=cv,
            method='predict_proba'
        )
        # Determine class order
        temp = clone(self.estimator_)
        temp.fit(X_reshaped, y_reshaped)
        self.classes_ = temp.classes_
        n_classes = len(self.classes_)
        self.thresholds_ = []
        for i in range(n_classes):
            if proba_oof.shape[1] == 2:
                if i == 1:
                    t = self._optimal_threshold(proba_oof[:, 1], y_reshaped)
                    self.thresholds_.append(t)
                else:
                    self.thresholds_.append(None)
            else:
                self.thresholds_.append(None)
        # Fit the original estimator on all data
        self.estimator_.fit(X, y)
        return self

    def _optimal_threshold(self, prob, labels, grid=np.linspace(0.0, 1.0, 101)):
        best_thr = 0.5
        best_f1 = 0.0
        for thr in grid:
            preds = (prob >= thr).astype(int)
            f1 = f1_score(labels, preds, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_thr = thr
        return best_thr

    def predict_proba(self, X):
        from sklearn.utils.validation import check_array, check_is_fitted
        check_is_fitted(self, 'estimator_')
        X = check_array(X)
        return self.estimator_.predict_proba(X)

    def predict(self, X):
        from sklearn.utils.validation import check_array, check_is_fitted
        check_is_fitted(self, 'estimator_')
        X = check_array(X)
        proba = self.estimator_.predict_proba(X)
        if len(self.thresholds_) == 2 and self.thresholds_[1] is not None:
            thr = self.thresholds_[1]
            preds = (proba[:, 1] >= thr).astype(int)
            return np.array([self.classes_[i] for i in preds])
        else:
            return self.classes_[np.argmax(proba, axis=1)]

# Set the model using the wrapper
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
if len(y) != 552 or _guard_counts != [243, 309]:
    raise RuntimeError(
        "ZMIANA ZADANIA: po wczytaniu danych jest " + str(len(y)) + " wierszy i liczności klas "
        + str(_guard_counts) + ", a dane wejściowe mają 552 wierszy i liczności [243, 309]. "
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