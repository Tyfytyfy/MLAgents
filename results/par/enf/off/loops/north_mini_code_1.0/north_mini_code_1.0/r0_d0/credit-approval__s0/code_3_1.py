import random
import pandas as pd
import numpy as np
import json
from sklearn.impute import KNNImputer
from sklearn.preprocessing import RobustScaler
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# === DATA_LOADING_START ===
# Load dataset
data = pd.read_csv('data.csv')

# CRITICAL DATA ISSUE: Drop rows where target 'class' is NaN
if data['class'].isnull().any():
    data = data.dropna(subset=['class'])

# Define feature and target
y = data['class']
X = data.drop(columns=['class'])
# Drop metadata columns if they exist
X = X.drop(columns=['StudyID', 'Age.3.categories', 'Country', 'Ethnicity', 'FamilyHistory', 'Lifestyle'], errors='ignore')

# Ensure all columns are numeric or properly encoded for sklearn
# Identify categorical columns and encode them to numeric
for col in X.columns:
    if X[col].dtype == 'object' or X[col].dtype.name == 'category':
        X[col] = X[col].astype('category').cat.codes
    elif X[col].dtype not in ['int64', 'float64']:
        X[col] = X[col].astype('float64')

# Encode target variable if it's categorical (string/object)
if y.dtype == 'object' or y.dtype.name == 'category':
    y = y.astype('category').cat.codes

# CRITICAL: Impute all features with median to ensure zero NaN before pipeline
for col in X.columns:
    if X[col].isnull().any():
        X[col].fillna(X[col].median(), inplace=True)
assert X.isnull().sum().sum() == 0, "Data contains NaN after imputation"
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# Define derived features based on domain knowledge of credit application data
# 1. DebtToIncomeRatio = A2 (numeric value, likely representing debt or payment amount) / A14 (numeric value, likely representing income or credit limit)
#    A high debt-to-income ratio indicates higher financial strain and is a critical factor in credit approval.
X['DebtToIncomeRatio'] = X['A2'] / X['A14']
# 2. CreditUtilization = A2 / A15 (A15 is a large numeric value, possibly representing total credit line)
#    High utilization suggests potential overextension and risk.
X['CreditUtilization'] = X['A2'] / X['A15']
# 3. TotalMonthlyObligations = A3 + A8 (A3 may represent number of existing credits, A8 may represent monthly payment amount)
#    Summing these provides a measure of total monthly financial obligations.
X['TotalMonthlyObligations'] = X['A3'] + X['A8']
# 4. AgeCategory = pd.qcut(X['A11'], q=3, labels=['Young', 'Middle', 'Senior']) but we need a numeric representation without fitting on data.
#    Instead, we define a binary flag: Senior = 1 if A11 > 60 else 0 (using a fixed threshold based on typical age ranges).
X['IsSenior'] = (X['A11'] > 60).astype(int)
# 5. FamilySupport = A6 == 'c' (assuming 'c' indicates family support present) converted to numeric via mapping (0/1).
#    We'll create a binary feature indicating if family support is present (using the most frequent category as reference).
X['FamilySupport'] = (X['A6'] == X['A6'].mode()[0]).astype(int)
# 6. LifestyleRisk = (A4 == 'u' | A5 == 'gg') (combining two lifestyle indicators to a binary flag).
#    This captures a subset of lifestyle attributes that may increase credit risk.
X['LifestyleRisk'] = ((X['A4'] == 'u') | (X['A5'] == 'gg')).astype(int)
# 7. ExperienceScore = A11 * A8 (multiplying years of experience by monthly payment, hypothesizing that longer experience with higher payments indicates stability).
X['ExperienceScore'] = X['A11'] * X['A8']
# 8. HighValueApplicant = (X['A15'] > 10000).astype(int) (using a fixed high-value threshold).
X['HighValueApplicant'] = (X['A15'] > 10000).astype(int)
# 9. LowIncomeFlag = (X['A14'] < 200).astype(int) (using a fixed low-income threshold).
X['LowIncomeFlag'] = (X['A14'] < 200).astype(int)
# 10. MultipleCreditCards = (X['A3'] > 2).astype(int) (indicating more than two existing credit accounts).
X['MultipleCreditCards'] = (X['A3'] > 2).astype(int)
# === FEATURE_ENGINEERING_END ===

# === DATA_SPLITTING_START ===
# The evaluation protocol is fixed and injected by the framework.
# No train_test_split here: every fit happens inside a validation fold,
# so no row can influence the score computed on itself.
# === DATA_SPLITTING_END ===

# === SCALING_START ===
# Identify numeric and categorical columns after feature engineering
numeric_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
categorical_cols = X.select_dtypes(include=['int8', 'int16', 'int32', 'category']).columns.tolist()

# Create transformers for numeric and categorical columns
numeric_transformer = Pipeline(steps=[('imputer', KNNImputer(n_neighbors=5)), ('scaler', RobustScaler())])
low_card_transformer = Pipeline(steps=[('imputer', KNNImputer(n_neighbors=5))])
high_card_transformer = Pipeline(steps=[('imputer', KNNImputer(n_neighbors=5))])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_cols),
        ('low_card', low_card_transformer, categorical_cols[:5]),
        ('high_card', high_card_transformer, categorical_cols[5:])
    ],
    remainder='drop'
)
# === SCALING_END ===

# === ALGORITHM_SELECTION_START ===
# Import the chosen algorithm
from sklearn.ensemble import RandomForestClassifier
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
# Define the model with the chosen algorithm and hyperparameters
model = RandomForestClassifier(n_estimators=300, max_depth=None, class_weight='balanced', n_jobs=-1, random_state=42)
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