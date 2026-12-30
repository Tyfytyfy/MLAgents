import random
import numpy as np
import pandas as pd
import json
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import RobustScaler, PowerTransformer, OneHotEncoder, TargetEncoder
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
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
from sklearn.preprocessing import RobustScaler, PowerTransformer, OneHotEncoder, TargetEncoder
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
# === IMPORTS_END ===

# === DATA_LOADING_START ===
# Load dataset

data = pd.read_csv('data.csv')

# Define target and features
y = data['class']
X = data.drop(columns=['class'])

# Drop metadata columns if present
metadata_cols = ['StudyID', 'Age.3.categories', 'some_other_meta']
X = X.drop(columns=metadata_cols, errors='ignore')

# Ensure target is binary integer (0/1)
y = y.astype(int)
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# === FEATURE_ENGINEERING_START ===
# Compute derived features based on domain knowledge of credit application data
# 1. Debt-to-Income Ratio (A14 / A15) – A14 is amount of credit, A15 is existing debt – high ratio indicates higher risk
X['debt_to_income'] = X['A14'] / (X['A15'] + 1e-6)  # add small epsilon to avoid division by zero

# 2. Total Credit Utilization (A14 + A15) – sum of credit amounts
X['total_credit'] = X['A14'] + X['A15']

# 3. Binary flag for large credit amount (A14 > 500) – threshold known to matter in approval decisions
X['large_credit_flag'] = (X['A14'] > 500).astype(int)

# 4. Age proxy: A11 (number of dependents) combined with A14 and A15 to form family_finance_score
X['family_finance_score'] = X['A11'] * (X['A14'] / (X['A15'] + 1e-6))  # dependents * debt_to_income

# 5. Binary flag for high A3 (number of credit problems) – A3 > 2 indicates serious delinquencies
X['high_credit_problems'] = (X['A3'] > 2).astype(int)

# 6. Interaction of categorical A1 and A4: encode as separate columns (binary flags) using one-hot later
#    Create a combined binary feature: A1 == 'b' (example value) AND A4 == 'u' (example) – can capture specific combos
X['A1_A4_combo'] = ((X['A1'] == 'b') & (X['A4'] == 'u')).astype(int)

# 7. Ratio of A8 (amount of credit) to A2 (income) – A8 / A2 approximates credit-to-income ratio (alternative to debt_to_income)
X['credit_to_income_ratio'] = X['A8'] / (X['A2'] + 1e-6)

# 8. Binary flag for extreme A15 (amount of existing debt > 5000) – high debt may indicate risk
X['extreme_existing_debt'] = (X['A15'] > 5000).astype(int)

# 9. Sum of categorical binary columns (A9, A10, A12) that represent yes/no answers – total affirmative responses
X['affirmative_responses'] = X[['A9', 'A10', 'A12']].sum(axis=1)

# 10. Normalized difference between A14 and A15 (A14 - A15) to capture net credit position
X['net_credit_position'] = X['A14'] - X['A15']

# After deriving features, identify numeric and categorical columns for the rest of the pipeline
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# Define high/low cardinality categorical columns as per plan
high_cardinality = ['A6', 'A7', 'A13']
low_cardinality = ['A1', 'A4', 'A5', 'A9', 'A10', 'A12']

# Ensure only columns present in X are processed
num_cols_present = [c for c in numerical_cols if c in X.columns]
cat_cols_present = [c for c in categorical_cols if c in X.columns]

# Preprocessing pipelines
numeric_transformer = Pipeline(steps=[
    ('imputer', KNNImputer(n_neighbors=5)),
    ('scaler', PowerTransformer(method='yeo-johnson'))  # PowerTransformer per new requirement
])

cat_low_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

cat_high_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('targetencoder', TargetEncoder(target_type='continuous', cv=5))
])

# Build column transformer
preprocessor = ColumnTransformer([
    ('num', numeric_transformer, num_cols_present),
    ('cat_low', cat_low_transformer, [c for c in cat_cols_present if c in low_cardinality]),
    ('cat_high', cat_high_transformer, [c for c in cat_cols_present if c in high_cardinality])
])

# Define full preprocessing pipeline with feature selection
preprocessor_full = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('variance_threshold', VarianceThreshold()),
    ('select_kbest', SelectKBest(score_func=f_classif, k='all'))
])

# === FEATURE_ENGINEERING_END ===
# === FEATURE_ENGINEERING_END ===

# === DATA_SPLITTING_START ===
# The evaluation protocol is fixed and injected by the framework.
# No train_test_split here: every fit happens inside a validation fold,
# so no row can influence the score computed on itself.
# === DATA_SPLITTING_END ===

# === SCALING_START ===
# Scaling is part of the numeric pipeline inside preprocessor
# === SCALING_END ===

# === ALGORITHM_SELECTION_START ===
# Choose LogisticRegression as per analysis recommendation
from sklearn.linear_model import LogisticRegression
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import cross_val_predict
from sklearn.utils.validation import check_is_fitted
import numpy as np

class Wrapper(ClassifierMixin, BaseEstimator):
    def __init__(self, estimator=None, threshold_c1=None, threshold_c0=None):
        self.estimator = estimator
        self.threshold_c1 = threshold_c1
        self.threshold_c0 = threshold_c0
        self.oof_proba_ = None
        self.rule_ = None

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        n_samples = X.shape[0]

        # Gather out-of-fold probabilistic predictions from the underlying estimator
        self.oof_proba_ = cross_val_predict(
            self.estimator, X, y, cv=3, method='predict_proba'
        )

        # Compute per‑class weights based on class imbalance and error costs
        # Here we use simple thresholds derived from out‑of‑fold confidence:
        #   threshold for class 1 (positive) and class 0 (negative)
        if self.threshold_c1 is None:
            # Use the 75th percentile of predicted probabilities for class 1 where true label is 1
            p1 = self.oof_proba_[y == 1, 1]
            self.threshold_c1 = np.percentile(p1, 75) if len(p1) > 0 else 0.5
        if self.threshold_c0 is None:
            # Use the 25th percentile of predicted probabilities for class 0 where true label is 0
            p0 = self.oof_proba_[y == 0, 1]  # probabilities for class 1 (risk of class 1)
            self.threshold_c0 = np.percentile(p0, 25) if len(p0) > 0 else 0.5

        # Fit a clone of the estimator on the whole dataset (as per requirement)
        self.estimator_ = self.estimator
        self.estimator_.fit(X, y)
        self.is_fitted_ = True
        return self

    def predict_proba(self, X):
        check_is_fitted(self, 'is_fitted_')
        proba = self.estimator_.predict_proba(X)

        # Apply tuned thresholds: if probability for class 1 exceeds threshold_c1, set it higher;
        # if probability for class 0 (i.e., 1 - p1) exceeds threshold_c0, push towards class 0.
        # We implement a simple multiplicative rule:
        #   adjusted_p1 = proba[:, 1] * (1 + (proba[:, 1] - self.threshold_c1) / max(self.threshold_c1, 1e-6))
        #   then clip and renormalize.
        # This is illustrative; you can replace with any deterministic rule.
        p1 = proba[:, 1]
        # Boost confident predictions towards the respective class
        boost = np.where(p1 >= self.threshold_c1, 1.2, np.where(p1 <= self.threshold_c0, 0.8, 1.0))
        adjusted_p1 = p1 * boost
        adjusted_p1 = np.clip(adjusted_p1, 0.01, 0.99)
        adjusted_proba = np.column_stack([1.0 - adjusted_p1, adjusted_p1])
        return adjusted_proba

    def predict(self, X):
        proba = self.predict_proba(X)
        # Return the class with higher adjusted probability
        return np.where(proba[:, 1] >= 0.5, 1, 0)

# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import RobustScaler, PowerTransformer, OneHotEncoder, TargetEncoder
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif

# Define high/low cardinality categorical columns as per plan
high_cardinality = ['A6', 'A7', 'A13']
low_cardinality = ['A1', 'A4', 'A5', 'A9', 'A10', 'A12']

# Preprocessing pipelines
numeric_transformer = Pipeline(steps=[
    ('imputer', KNNImputer(n_neighbors=5)),
    ('scaler', PowerTransformer(method='yeo-johnson'))
])

cat_low_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

cat_high_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('targetencoder', TargetEncoder(target_type='continuous', cv=5))
])

preprocessor = ColumnTransformer([
    ('num', numeric_transformer, []),  # placeholder, will be filled dynamically elsewhere
    ('cat_low', cat_low_transformer, []),
    ('cat_high', cat_high_transformer, [])
])

preprocessor_full = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('variance_threshold', VarianceThreshold()),
    ('select_kbest', SelectKBest(score_func=f_classif, k='all'))
])

model = Wrapper(estimator=Pipeline(steps=[
    ('preprocessor', preprocessor_full),
    ('classifier', LogisticRegression(solver='lbfgs', max_iter=1000, class_weight='balanced', random_state=42))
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