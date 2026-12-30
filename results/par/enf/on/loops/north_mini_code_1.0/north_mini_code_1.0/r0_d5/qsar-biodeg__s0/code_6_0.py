# === IMPORTS_START ===
import random
import numpy as np
import pandas as pd
import json
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import SelectKBest, mutual_info_classif, VarianceThreshold
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.ensemble import VotingClassifier, StackingClassifier
from sklearn.feature_selection import SelectFromModel
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
# === IMPORTS_END ===
# === IMPORTS_END ===

# === DATA_LOADING_START ===
data = pd.read_csv('data.csv')
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
y = data['Class']
X = data.drop(columns=['Class'])
# Drop metadata columns if they exist
X = X.drop(columns=['StudyID', 'Age.3.categories', 'Age.3.categories'], errors='ignore')
data = data.drop(columns=['StudyID', 'Age.3.categories', 'Age.3.categories'], errors='ignore')
# Drop specified features
features_to_drop = ['V4', 'V19', 'V20', 'V21', 'V24', 'V25', 'V26', 'V29', 'V32', 'V35', 'V40']
X = X.drop(columns=features_to_drop, errors='ignore')
data = data.drop(columns=features_to_drop, errors='ignore')
# Identify column types after dropping
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
# Outlier treatment for specific numeric columns (cap using IQR)
def cap_outliers_iqr(series, lower=1.5, upper=1.5):
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - lower * iqr
    upper_bound = q3 + upper * iqr
    return series.clip(lower_bound, upper_bound)
for col in ['V12', 'V30', 'V41']:
    if col in X.columns:
        X[col] = cap_outliers_iqr(X[col])
if categorical_cols:
    # Impute categorical columns with most frequent value
    cat_imputer = SimpleImputer(strategy='most_frequent')
    X[categorical_cols] = cat_imputer.fit_transform(X[categorical_cols])
# SimpleImputer for numerical columns
num_imputer = SimpleImputer(strategy='median')
if numerical_cols:
    X[numerical_cols] = num_imputer.fit_transform(X[numerical_cols])
# === FEATURE_ENGINEERING_END ===

# === DATA_SPLITTING_START ===
# The evaluation protocol is fixed and injected by the framework.
# No train_test_split here: every fit happens inside a validation fold,
# so no row can influence the score computed on itself.
# === DATA_SPLITTING_END ===

# === SCALING_START ===
# Scaling will be part of the pipeline
# === SCALING_END ===

# === ALGORITHM_SELECTION_START ===
from sklearn.ensemble import RandomForestClassifier
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
from sklearn.preprocessing import LabelEncoder

# === FEATURE_ENGINEERING_START ===
y = data['Class']
# Label encode the target variable
categorical_cols = ['V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'V7', 'V8', 'V9', 'V10', 'V11', 'V12', 'V13', 'V14', 'V15', 'V16', 'V17', 'V18', 'V19', 'V20', 'V21', 'V22', 'V23', 'V24', 'V25', 'V26', 'V27', 'V28', 'V29', 'V30', 'V31', 'V32', 'V33', 'V34', 'V35', 'V36', 'V37', 'V38', 'V39', 'V40', 'V41']
X = data.drop(columns=['Class'])
# Drop metadata columns if they exist
X = X.drop(columns=['StudyID', 'Age.3.categories', 'Age.3.categories'], errors='ignore')
data = data.drop(columns=['StudyID', 'Age.3.categories', 'Age.3.categories'], errors='ignore')
# Drop specified features
features_to_drop = ['V4', 'V19', 'V20', 'V21', 'V24', 'V25', 'V26', 'V29', 'V32', 'V35', 'V40']
X = X.drop(columns=features_to_drop, errors='ignore')
data = data.drop(columns=features_to_drop, errors='ignore')
# Identify column types after dropping
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
# Outlier treatment for specific numeric columns (cap using IQR)
def cap_outliers_iqr(series, lower=1.5, upper=1.5):
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - lower * iqr
    upper_bound = q3 + upper * iqr
    return series.clip(lower_bound, upper_bound)
for col in ['V12', 'V30', 'V41']:
    if col in X.columns:
        X[col] = cap_outliers_iqr(X[col])
if categorical_cols:
    # Impute categorical columns with most frequent value
    cat_imputer = SimpleImputer(strategy='most_frequent')
    X[categorical_cols] = cat_imputer.fit_transform(X[categorical_cols])
# SimpleImputer for numerical columns
num_imputer = SimpleImputer(strategy='median')
if numerical_cols:
    X[numerical_cols] = num_imputer.fit_transform(X[numerical_cols])
# === FEATURE_ENGINEERING_END ===

# === DATA_SPLITTING_START ===
# Prepare data for pipeline: separate features and target
X = X
# Encode target
le = LabelEncoder()
y = le.fit_transform(y)
# Split data into train/test (for final evaluation)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
# === DATA_SPLITTING_END ===

# === SCALING_START ===
# Scaling will be part of the pipeline
# === SCALING_END ===

# === ALGORITHM_SELECTION_START ===
from sklearn.ensemble import RandomForestClassifier
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
# Define pipeline steps
model = Pipeline([
    ('preprocessor', ColumnTransformer([
        ('num', Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler()),
            ('selector', SelectKBest(mutual_info_classif, k=20)),
            ('var_thresh', VarianceThreshold(threshold=0.01)),
            ('sel_from_model', SelectFromModel(ExtraTreesClassifier(random_state=42)))
        ]), numerical_cols),
    ])),
    ('classifier', RandomForestClassifier(n_estimators=200, max_depth=None, min_samples_split=2, min_samples_leaf=1, random_state=42))
])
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
# === HYPERPARAMETERS_END ===

# === MODEL_TRAINING_START ===
pass
# === MODEL_TRAINING_END ===

# === PREDICTION_START ===
skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
fold_metrics = []
for fold_num, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
    X_train_fold = X.iloc[train_idx]
    X_test_fold = X.iloc[test_idx]
    y_train_fold = y.iloc[train_idx]
    y_test_fold = y.iloc[train_idx]
    model.fit(X_train_fold, y_train_fold)
    y_pred_fold = model.predict(X_test_fold)
    try:
        y_proba_fold = model.predict_proba(X_test_fold)[:, 1]
    except Exception:
        y_proba_fold = model.predict(X_test_fold)
    acc = np.mean(y_pred_fold == y_test_fold)
    prec = (np.sum((y_pred_fold == 1) & (y_test_fold == 1)) /
            np.sum(y_pred_fold == 1) if np.sum(y_pred_fold == 1) > 0 else 0.0)
    rec = (np.sum((y_pred_fold == 1) & (y_test_fold == 1)) /
            np.sum(y_test_fold == 1) if np.sum(y_test_fold == 1) > 0 else 0.0)
    f1_val = (2 * prec * rec /
              (prec + rec) if (prec + rec) > 0 else 0.0)
    try:
        auc = roc_auc_score(y_test_fold, y_proba_fold)
    except Exception:
        auc = 0.0
    fold_metrics.append({'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1_val, 'roc_auc': auc})
    print(f"Fold {fold_num} Accuracy: {acc}")
    print(f"Fold {fold_num} Precision: {prec}")
    print(f"Fold {fold_num} Recall: {rec}")
    print(f"Fold {fold_num} F1 Score: {f1_val}")
    print(f"Fold {fold_num} ROC AUC: {auc}")
print(f"Accuracy: {np.mean([m['accuracy'] for m in fold_metrics])}")
print(f"Precision: {np.mean([m['precision'] for m in fold_metrics])}")
print(f"Recall: {np.mean([m['recall'] for m in fold_metrics])}")
print(f"F1 Score: {np.mean([m['f1'] for m in fold_metrics])}")
print(f"ROC AUC: {np.mean([m['roc_auc'] for m in fold_metrics])}")
# === PREDICTION_END ===

# === FEATURE_IMPORTANCE_START ===
import json
feature_names = list(X.columns) if hasattr(X, 'columns') else [f'feature_{i}' for i in range(X.shape[1])]
if hasattr(model, 'feature_importances_'):
    importance_dict = {name: float(imp) for name, imp in zip(feature_names, model.feature_importances_)}
elif hasattr(model, 'coef_'):
    if len(model.coef_.shape) == 1:
        importance_dict = {name: float(abs(coef)) for name, coef in zip(feature_names, model.coef_)}
    else:
        importance_dict = {name: float(abs(coef.mean())) for name, coef in zip(feature_names, model.coef_.T)}
else:
    importance_dict = {}
with open('feature_importance.json', 'w') as f:
    json.dump(importance_dict, f)
# === FEATURE_IMPORTANCE_END ===