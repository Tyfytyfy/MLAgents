import random
import pandas as pd
import numpy as np
import json
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# === DATA_LOADING_START ===
# Load the dataset
# Since we need to ensure data is valid, we load it and inspect
# Assume data.csv exists; for safety we load with low memory to avoid dtype issues
# We'll also load a small sample for debugging if needed

data = pd.read_csv('data.csv')
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# 1. Define target and features
y = data['band_type']
# Ensure target is numeric (0/1) if categorical; we convert using label encoding
from sklearn.preprocessing import LabelEncoder
y = LabelEncoder().fit_transform(y)

X = data.drop(columns=['band_type'])

# 2. Drop irrelevant identifiers (ignore if not present)
X = X.drop(columns=['customer', 'job_number', 'unit_number', 'press', 'press_type', 'cylinder_division', 'paper_mill_location'], errors='ignore')

# 3. Separate numeric and categorical columns AFTER dropping identifiers
numeric_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# 4. Define preprocessing pipelines for numeric and categorical features
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),  # Simple median imputer to avoid KNN issues with mixed types
    ('scaler', RobustScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))  # OneHotEncoder directly
])

# 5. ColumnTransformer to apply pipelines
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_cols),
        ('cat', categorical_transformer, categorical_cols)
    ],
    remainder='drop'
)

# 6. Build the full pipeline with classifier
model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(
        n_estimators=200,
        random_state=RANDOM_SEED,
        class_weight='balanced',
        n_jobs=-1
    ))
])
# === FEATURE_ENGINEERING_END ===

# === DATA_SPLITTING_START ===
# The evaluation protocol is fixed and injected by the framework.
# No train_test_split here: every fit happens inside a validation fold,
# so no row can influence the score computed on itself.
# === DATA_SPLITTING_END ===

# === SCALING_START ===
# Scaling is included as a step inside the preprocessor pipeline
# === SCALING_END ===

# === ALGORITHM_SELECTION_START ===
# RandomForestClassifier is already defined in the pipeline
import pandas as pd
import numpy as np
import json
import random
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier, VotingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# === DATA_LOADING_START ===
# Load the dataset
# Since we need to ensure data is valid, we load it and inspect
# Assume data.csv exists; for safety we load with low memory to avoid dtype issues
# We'll also load a small sample for debugging if needed

data = pd.read_csv('data.csv')
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# 1. Define target and features
y = data['band_type']
# Ensure target is numeric (0/1) if categorical; we convert using label encoding
from sklearn.preprocessing import LabelEncoder
y = LabelEncoder().fit_transform(y)

X = data.drop(columns=['band_type'])

# 2. Drop irrelevant identifiers (ignore if not present)
X = X.drop(columns=['customer', 'job_number', 'unit_number', 'press', 'press_type', 'cylinder_division', 'paper_mill_location'], errors='ignore')

# 3. Separate numeric and categorical columns AFTER dropping identifiers
numeric_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# 4. Define preprocessing pipelines for numeric and categorical features
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', RobustScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

# 5. ColumnTransformer to apply pipelines
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_cols),
        ('cat', categorical_transformer, categorical_cols)
    ],
    remainder='drop'
)

# Build individual members (unfitted)
rf_clf = RandomForestClassifier(
    n_estimators=200,
    random_state=RANDOM_SEED,
    class_weight='balanced',
    n_jobs=-1
)

gb_clf = GradientBoostingClassifier(
    random_state=RANDOM_SEED,
    n_jobs=-1
)

et_clf = ExtraTreesClassifier(
    n_estimators=200,
    random_state=RANDOM_SEED,
    class_weight='balanced',
    n_jobs=-1
)

# Meta-learner for stacking
meta_learner = LogisticRegression(random_state=RANDOM_SEED)

# Define ensemble strategies (VotingClassifier - soft voting)
ensemble_voting = VotingClassifier(
    estimators=[
        ('rf', rf_clf),
        ('gb', gb_clf),
        ('et', et_clf)
    ],
    voting='soft'
)

# StackingClassifier with logistic regression meta-learner
ensemble_stacking = StackingClassifier(
    estimators=[
        ('rf', rf_clf),
        ('gb', gb_clf),
        ('et', et_clf)
    ],
    final_estimator=meta_learner,
    cv=3
)

# === FEATURE_ENGINEERING_END ===

# === DATA_SPLITTING_START ===
# Data splitting is done within the cross-validation loop
# === DATA_SPLITTING_END ===

# === SCALING_START ===
# Scaling is included as a step inside the preprocessor pipeline
# === SCALING_END ===

# === ALGORITHM_SELECTION_START ===
# Ensemble model definition (choose one)
model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', ensemble_stacking)
])
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
import pandas as pd
import numpy as np
import json
import random
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier, VotingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# === DATA_LOADING_START ===
# Load the dataset
# Since we need to ensure data is valid, we load it and inspect
# Assume data.csv exists; for safety we load with low memory to avoid dtype issues
# We'll also load a small sample for debugging if needed

data = pd.read_csv('data.csv')
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# 1. Define target and features
y = data['band_type']
# Ensure target is numeric (0/1) if categorical; we convert using label encoding
from sklearn.preprocessing import LabelEncoder
y = LabelEncoder().fit_transform(y)

X = data.drop(columns=['band_type'])

# 2. Drop irrelevant identifiers (ignore if not present)
X = X.drop(columns=['customer', 'job_number', 'unit_number', 'press', 'press_type', 'cylinder_division', 'paper_mill_location'], errors='ignore')

# 3. Separate numeric and categorical columns AFTER dropping identifiers
numeric_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# 4. Define preprocessing pipelines for numeric and categorical features
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', RobustScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

# 5. ColumnTransformer to apply pipelines
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_cols),
        ('cat', categorical_transformer, categorical_cols)
    ],
    remainder='drop'
)

# Build individual members (unfitted)
rf_clf = RandomForestClassifier(
    n_estimators=200,
    random_state=RANDOM_SEED,
    class_weight='balanced',
    n_jobs=-1
)

gb_clf = GradientBoostingClassifier(
    random_state=RANDOM_SEED,
    n_jobs=-1
)

et_clf = ExtraTreesClassifier(
    n_estimators=200,
    random_state=RANDOM_SEED,
    class_weight='balanced',
    n_jobs=-1
)

# Meta-learner for stacking
meta_learner = LogisticRegression(random_state=RANDOM_SEED)

# === FEATURE_ENGINEERING_END ===

# === DATA_SPLITTING_START ===
# Data splitting is done within the cross-validation loop
# === DATA_SPLITTING_END ===

# === SCALING_START ===
# Scaling is included as a step inside the preprocessor pipeline
# === SCALING_END ===

# === ALGORITHM_SELECTION_START ===
# Choose VotingClassifier (soft voting) as the ensemble
ensemble = VotingClassifier(
    estimators=[
        ('rf', rf_clf),
        ('gb', gb_clf),
        ('et', et_clf)
    ],
    voting='soft'
)

# Final pipeline
model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', ensemble)
])
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
# Hyperparameters are defined above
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
# === HYPERPARAMETERS_END ===

# === MODEL_TRAINING_START ===
# Model training is done within the cross-validation loop
# === MODEL_TRAINING_END ===

# === PREDICTION_START ===
skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_SEED)
fold_metrics = []
for fold_num, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
    X_train_fold, X_test_fold = X.iloc[train_idx], X.iloc[test_idx]
    y_train_fold, y_test_fold = y.iloc[train_idx], y.iloc[test_idx]

    clf = model
    clf.fit(X_train_fold, y_train_fold)
    y_pred_fold = clf.predict(X_test_fold)
    y_proba_fold = clf.predict_proba(X_test_fold)

    acc = accuracy_score(y_test_fold, y_pred_fold)
    prec = precision_score(y_test_fold, y_pred_fold, average='weighted', zero_division=0)
    rec = recall_score(y_test_fold, y_pred_fold, average='weighted', zero_division=0)
    f1_val = f1_score(y_test_fold, y_pred_fold, average='weighted', zero_division=0)
    try:
        if y_proba_fold.shape[1] == 2:
            auc = roc_auc_score(y_test_fold, y_proba_fold[:, 1])
        else:
            auc = roc_auc_score(y_test_fold, y_proba_fold, multi_class='ovr', average='weighted')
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
# Use the preprocessor to get feature names after transformation
preprocessor = model.named_steps['preprocessor']
feature_names = []
for name, trans, cols in preprocessor.transformers_:
    if trans is not None:
        if name == 'num':
            feature_names.extend(cols)
        elif name == 'cat':
            encoder = trans.named_steps['encoder']
            cat_feature_names = encoder.get_feature_names_out(cols)
            feature_names.extend(cat_feature_names)
    else:
        continue

if hasattr(model.named_steps['classifier'], 'feature_importances_'):
    importances = model.named_steps['classifier'].feature_importances_
    if len(feature_names) != len(importances):
        min_len = min(len(feature_names), len(importances))
        feature_names = feature_names[:min_len]
        importances = importances[:min_len]
    importance_dict = {name: float(imp) for name, imp in zip(feature_names, importances)}
elif hasattr(model.named_steps['classifier'], 'coef_'):
    coef = model.named_steps['classifier'].coef_
    if len(coef.shape) == 1:
        importance_dict = {name: float(abs(c)) for name, c in zip(feature_names, coef)}
    else:
        importance_dict = {name: float(abs(c.mean())) for name, c in zip(feature_names, coef.T)}
else:
    importance_dict = {}

with open('feature_importance.json', 'w') as f:
    json.dump(importance_dict, f, indent=4)
# === FEATURE_IMPORTANCE_END ===
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
import pandas as pd
import numpy as np
import json
import random
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier, VotingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# === DATA_LOADING_START ===
# Load the dataset
# Since we need to ensure data is valid, we load it and inspect
# Assume data.csv exists; for safety we load with low memory to avoid dtype issues
# We'll also load a small sample for debugging if needed

data = pd.read_csv('data.csv')
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# 1. Define target and features
y = data['band_type']
# Ensure target is numeric (0/1) if categorical; we convert using label encoding
from sklearn.preprocessing import LabelEncoder
y = LabelEncoder().fit_transform(y)

X = data.drop(columns=['band_type'])

# 2. Drop irrelevant identifiers (ignore if not present)
X = X.drop(columns=['customer', 'job_number', 'unit_number', 'press', 'press_type', 'cylinder_division', 'paper_mill_location'], errors='ignore')

# 3. Separate numeric and categorical columns AFTER dropping identifiers
numeric_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# 4. Define preprocessing pipelines for numeric and categorical features
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', RobustScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

# 5. ColumnTransformer to apply pipelines
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_cols),
        ('cat', categorical_transformer, categorical_cols)
    ],
    remainder='drop'
)

# Build individual members (unfitted)
rf_clf = RandomForestClassifier(
    n_estimators=200,
    random_state=RANDOM_SEED,
    class_weight='balanced',
    n_jobs=-1
)

gb_clf = GradientBoostingClassifier(
    random_state=RANDOM_SEED,
    n_jobs=-1
)

et_clf = ExtraTreesClassifier(
    n_estimators=200,
    random_state=RANDOM_SEED,
    class_weight='balanced',
    n_jobs=-1
)

# Meta-learner for stacking
meta_learner = LogisticRegression(random_state=RANDOM_SEED)

# === FEATURE_ENGINEERING_END ===

# === DATA_SPLITTING_START ===
# Data splitting is done within the cross-validation loop
# === DATA_SPLITTING_END ===

# === SCALING_START ===
# Scaling is included as a step inside the preprocessor pipeline
# === SCALING_END ===

# === ALGORITHM_SELECTION_START ===
# Choose VotingClassifier (soft voting) as the ensemble
ensemble = VotingClassifier(
    estimators=[
        ('rf', rf_clf),
        ('gb', gb_clf),
        ('et', et_clf)
    ],
    voting='soft'
)

# Final pipeline
model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', ensemble)
])
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
# Hyperparameters are defined above
# === HYPERPARAMETERS_END ===

# === MODEL_TRAINING_START ===
# Model training is done within the cross-validation loop
# === MODEL_TRAINING_END ===

# === PREDICTION_START ===
skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_SEED)
fold_metrics = []
for fold_num, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
    X_train_fold, X_test_fold = X.iloc[train_idx], X.iloc[test_idx]
    y_train_fold, y_test_fold = y.iloc[train_idx], y.iloc[test_idx]

    clf = model
    clf.fit(X_train_fold, y_train_fold)
    y_pred_fold = clf.predict(X_test_fold)
    y_proba_fold = clf.predict_proba(X_test_fold)

    acc = accuracy_score(y_test_fold, y_pred_fold)
    prec = precision_score(y_test_fold, y_pred_fold, average='weighted', zero_division=0)
    rec = recall_score(y_test_fold, y_pred_fold, average='weighted', zero_division=0)
    f1_val = f1_score(y_test_fold, y_pred_fold, average='weighted', zero_division=0)
    try:
        if y_proba_fold.shape[1] == 2:
            auc = roc_auc_score(y_test_fold, y_proba_fold[:, 1])
        else:
            auc = roc_auc_score(y_test_fold, y_proba_fold, multi_class='ovr', average='weighted')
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
# Use the preprocessor to get feature names after transformation
preprocessor = model.named_steps['preprocessor']
feature_names = []
for name, trans, cols in preprocessor.transformers_:
    if trans is not None:
        if name == 'num':
            feature_names.extend(cols)
        elif name == 'cat':
            encoder = trans.named_steps['encoder']
            cat_feature_names = encoder.get_feature_names_out(cols)
            feature_names.extend(cat_feature_names)
    else:
        continue

if hasattr(model.named_steps['classifier'], 'feature_importances_'):
    importances = model.named_steps['classifier'].feature_importances_
    if len(feature_names) != len(importances):
        min_len = min(len(feature_names), len(importances))
        feature_names = feature_names[:min_len]
        importances = importances[:min_len]
    importance_dict = {name: float(imp) for name, imp in zip(feature_names, importances)}
elif hasattr(model.named_steps['classifier'], 'coef_'):
    coef = model.named_steps['classifier'].coef_
    if len(coef.shape) == 1:
        importance_dict = {name: float(abs(c)) for name, c in zip(feature_names, coef)}
    else:
        importance_dict = {name: float(abs(c.mean())) for name, c in zip(feature_names, coef.T)}
else:
    importance_dict = {}

with open('feature_importance.json', 'w') as f:
    json.dump(importance_dict, f, indent=4)
# === FEATURE_IMPORTANCE_END ===
# === HYPERPARAMETERS_END ===

# === MODEL_TRAINING_START ===
# Model training is done within the cross-validation loop
# === MODEL_TRAINING_END ===

# === PREDICTION_START ===
skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_SEED)
fold_metrics = []
for fold_num, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
    X_train_fold, X_test_fold = X.iloc[train_idx], X.iloc[test_idx]
    y_train_fold, y_test_fold = y.iloc[train_idx], y.iloc[test_idx]

    clf = model
    clf.fit(X_train_fold, y_train_fold)
    y_pred_fold = clf.predict(X_test_fold)
    y_proba_fold = clf.predict_proba(X_test_fold)

    acc = accuracy_score(y_test_fold, y_pred_fold)
    prec = precision_score(y_test_fold, y_pred_fold, average='weighted', zero_division=0)
    rec = recall_score(y_test_fold, y_pred_fold, average='weighted', zero_division=0)
    f1_val = f1_score(y_test_fold, y_pred_fold, average='weighted', zero_division=0)
    try:
        if y_proba_fold.shape[1] == 2:
            auc = roc_auc_score(y_test_fold, y_proba_fold[:, 1])
        else:
            auc = roc_auc_score(y_test_fold, y_proba_fold, multi_class='ovr', average='weighted')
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
# Use the preprocessor to get feature names after transformation
preprocessor = model.named_steps['preprocessor']
feature_names = []
for name, trans, cols in preprocessor.transformers_:
    if trans is not None:
        # For numeric columns, we have the original column names
        if name == 'num':
            feature_names.extend(cols)
        # For categorical columns, we need to expand the one-hot encoded names
        elif name == 'cat':
            # Get the one-hot encoder
            encoder = trans.named_steps['encoder']
            # Get the feature names after one-hot encoding
            cat_feature_names = encoder.get_feature_names_out(cols)
            feature_names.extend(cat_feature_names)
    else:
        continue

if hasattr(model.named_steps['classifier'], 'feature_importances_'):
    importances = model.named_steps['classifier'].feature_importances_
    # Ensure the lengths match; if not, truncate or pad
    if len(feature_names) != len(importances):
        # This can happen if some features were dropped; we'll align by index
        min_len = min(len(feature_names), len(importances))
        feature_names = feature_names[:min_len]
        importances = importances[:min_len]
    importance_dict = {name: float(imp) for name, imp in zip(feature_names, importances)}
elif hasattr(model.named_steps['classifier'], 'coef_'):
    coef = model.named_steps['classifier'].coef_
    if len(coef.shape) == 1:
        importance_dict = {name: float(abs(c)) for name, c in zip(feature_names, coef)}
    else:
        importance_dict = {name: float(abs(c.mean())) for name, c in zip(feature_names, coef.T)}
else:
    importance_dict = {}

with open('feature_importance.json', 'w') as f:
    json.dump(importance_dict, f, indent=4)
# === FEATURE_IMPORTANCE_END ===