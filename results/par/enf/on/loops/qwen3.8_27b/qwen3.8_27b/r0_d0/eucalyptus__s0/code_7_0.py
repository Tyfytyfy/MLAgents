# === IMPORTS_START ===
import random
import pandas as pd
import numpy as np
import json
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
# === IMPORTS_END ===

# === DATA_LOADING_START ===
data = pd.read_csv('data.csv')

# Target Variable Cleanup: Drop rows where target is NaN
data = data.dropna(subset=['Utility'])

# Encode target to integers if it's categorical (object/category)
if y_dtype_check := data['Utility'].dtype.name in ['object', 'category']:
    le = LabelEncoder()
    data['Utility'] = le.fit_transform(data['Utility'])

# Define y and X as per critical instructions
y = data['Utility']
X = data.drop(columns=['Utility'])

# Drop specified metadata features
X = X.drop(columns=['Abbrev', 'Locality', 'Map_Ref', 'Latitude'], errors='ignore')

# Identify column types from the reduced X
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# === FEATURE_ENGINEERING_START ===
# Identify columns for the pipeline based on the reduced X (after dropping metadata)
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# Define preprocessing steps for the Pipeline
# 1. Numerical Handling:
#    - Impute missing values using KNNImputer (robust to multivariate relationships)
#    - Scale using StandardScaler
num_transformer = Pipeline(steps=[
    ('imputer', KNNImputer(n_neighbors=5)),
    ('scaler', StandardScaler())
])

# 2. Categorical Handling:
#    - Impute missing values using SimpleImputer (most frequent)
#    - Encode using OneHotEncoder as per requirements.
#    - handle_unknown='ignore' is critical to prevent errors if new categories appear in test folds.
#    - drop='if_binary' helps reduce dimensionality for binary categories, though standard OHE is requested.
#    - sparse_output=False ensures we get a dense array for downstream algorithms if needed, 
#      but StandardScaler and most classifiers handle sparse fine. We'll stick to default sparse for memory efficiency 
#      unless the ensemble requires dense, but VotingClassifier handles mixed types well if all produce dense or we convert.
#      Actually, StandardScaler inside num_transformer outputs dense. 
#      To be safe and consistent with previous working code that used dense, let's force dense output 
#      or let the pipeline handle it. OneHotEncoder in sklearn outputs sparse by default. 
#      LogisticRegression and Tree-based models accept sparse. 
#      However, the previous error 'AttributeError: numpy.ndarray object has no attribute columns' 
#      suggests a mismatch. Let's ensure we are consistent. 
#      The requirement is OneHotEncoder. 
cat_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=True))
])

# Combine into a single Preprocessor
preprocessor = ColumnTransformer(
    transformers=[
        ('num', num_transformer, numerical_cols),
        ('cat', cat_transformer, categorical_cols)
    ],
    remainder='drop' # Drop any other columns if present (should be none after dropping metadata)
)

# Define ensemble members from different families
# Member 1: Logistic Regression (Linear model family)
logreg = LogisticRegression(max_iter=1000, multi_class='multinomial', solver='lbfgs', C=1.0, random_state=42)

# Member 2: Extra Trees (Tree-based ensemble)
extra_trees = ExtraTreesClassifier(n_estimators=100, random_state=42, n_jobs=-1)

# Member 3: Gradient Boosting (Boosting family)
gradient_boosting = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)

# Create the Voting Classifier (Soft voting)
# Note: Soft voting requires all estimators to have predict_proba. 
# All selected estimators support this.
ensemble_clf = VotingClassifier(
    estimators=[
        ('lr', logreg),
        ('et', extra_trees),
        ('gb', gradient_boosting)
    ],
    voting='soft'
)

# Final Model Pipeline: Preprocessor + Ensemble Classifier
model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', ensemble_clf)
])
# === FEATURE_ENGINEERING_END ===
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
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import VotingClassifier, ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
# Construct the Pipeline with preprocessing steps and the ensemble classifier
# 1. Imputation: KNNImputer for numerical, SimpleImputer for categorical
# 2. Encoding: OrdinalEncoder for categorical columns (if any exist)
# 3. Scaling: StandardScaler for numerical features
# 4. Classifier: Ensemble of different model families

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline as Pipe
from sklearn.ensemble import VotingClassifier

# Preprocessor for Numerical
num_transformer = Pipe(steps=[
    ('imputer', KNNImputer(n_neighbors=5)),
    ('scaler', StandardScaler())
])

# Preprocessor for Categorical
cat_transformer = Pipe(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
])

# Combine into a single Preprocessor
preprocessor = ColumnTransformer(
    transformers=[
        ('num', num_transformer, numerical_cols),
        ('cat', cat_transformer, categorical_cols)
    ],
    remainder='drop' # Drop any other columns if present
)

# Define ensemble members from different families
# Member 1: Logistic Regression (Current best, Linear model family)
logreg = LogisticRegression(max_iter=1000, multi_class='multinomial', solver='lbfgs', C=1.0, random_state=42)

# Member 2: Extra Trees (Tree-based ensemble, different from Gradient Boosting)
extra_trees = ExtraTreesClassifier(n_estimators=100, random_state=42, n_jobs=-1)

# Member 3: Gradient Boosting (Boosting family)
# Note: GradientBoostingClassifier does NOT accept n_jobs parameter in older sklearn versions
gradient_boosting = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)

# Create the Voting Classifier (Soft voting)
# We use 'soft' voting to leverage probability outputs
ensemble_clf = VotingClassifier(
    estimators=[
        ('lr', logreg),
        ('et', extra_trees),
        ('gb', gradient_boosting)
    ],
    voting='soft'
)

# Final Model Pipeline: Preprocessor + Ensemble Classifier
model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', ensemble_clf)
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
if len(y) != 588 or _guard_counts != [82, 83, 103, 144, 176]:
    raise RuntimeError(
        "ZMIANA ZADANIA: po wczytaniu danych jest " + str(len(y)) + " wierszy i liczności klas "
        + str(_guard_counts) + ", a dane wejściowe mają 588 wierszy i liczności [82, 83, 103, 144, 176]. "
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
