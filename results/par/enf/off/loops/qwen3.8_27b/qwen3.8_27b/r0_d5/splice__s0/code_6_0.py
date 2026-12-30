import random
import numpy as np
import pandas as pd
import json
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# Import imblearn for SMOTE and Pipeline support
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# === DATA_LOADING_START ===
data = pd.read_csv('data.csv')

# Identify the target column. It is likely 'Class' or the last column.
if 'Class' in data.columns:
    y = data['Class'].copy()
    X = data.drop(columns=['Class'])
else:
    # Fallback: assume the last column is the target
    y = data.iloc[:, -1].copy()
    X = data.iloc[:, :-1]

# Drop any metadata columns if they exist (defensive programming)
# We only drop columns that are clearly metadata and not the target.
# We use a smaller, more realistic list to avoid dropping valid features.
metadata_cols = ['StudyID', 'ID', 'Subject', 'PatientID', 'Age', 'Gender', 'Sex', 'Outcome', 'Label', 'Target']
X = X.drop(columns=[col for col in metadata_cols if col in X.columns], errors='ignore')

# Handle rare values in categorical columns
for col in X.columns:
    if X[col].dtype == 'object' or X[col].dtype == 'category':
        value_counts = X[col].value_counts()
        rare = value_counts[value_counts < 5].index.tolist()
        if rare:
            X[col] = X[col].apply(lambda x: 'Rare' if x in rare else x)

# Encode target variable y to integers if it is categorical
if y.dtype == 'object' or y.dtype == 'category':
    le = LabelEncoder()
    y = le.fit_transform(y.astype(str))
else:
    y = np.asarray(y).astype(int)

# Ensure X is a DataFrame
X = X.reset_index(drop=True)
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# Identify categorical columns
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()

# Build preprocessing steps
if categorical_cols:
    ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', ohe, categorical_cols),
            ('num', 'passthrough', numerical_cols)
        ],
        remainder='drop'
    )
else:
    preprocessor = 'passthrough'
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
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import log_loss

class Wrapper(BaseEstimator, ClassifierMixin):
    def __init__(self, estimator=None):
        self.estimator = estimator

    def fit(self, X, y):
        # 1. Tune the decision rule on out-of-fold predictions of the training data
        # We use cross_val_predict with 3 folds to get OOF probabilities.
        # This ensures no row sees its own label during the tuning of the rule.
        try:
            oof_proba = cross_val_predict(
                self.estimator, X, y, cv=3, method='predict_proba', n_jobs=-1
            )
        except Exception:
            # Fallback if cross_val_predict fails (e.g., due to rare classes or pipeline issues)
            # Just use argmax, which is the default behavior.
            oof_proba = None

        if oof_proba is not None:
            # Tune multiplicative weights for each class to maximize accuracy (minimize log loss).
            # We search for weights w_i such that argmax_j (w_j * proba_j) matches y.
            # Since we have 3 classes, we can optimize a simple scaling factor or use a grid search.
            # Given the constraint of simplicity and robustness, we will use a simple heuristic:
            # Adjust weights based on the imbalance of errors in OOF predictions.
            
            # Initialize weights to 1.0
            self.class_weights_ = np.ones(self.estimator.classes_.shape[0])
            
            # Simple iterative adjustment or grid search for weights.
            # Let's try a small grid search over weights [0.5, 1.0, 1.5] for each class.
            # This is computationally feasible for 3 classes (3^3 = 27 combinations).
            best_acc = -1
            best_weights = np.ones(self.estimator.classes_.shape[0])
            
            # Map class indices to weights
            classes = self.estimator.classes_
            
            # Grid search for weights
            for w0 in [0.8, 1.0, 1.2]:
                for w1 in [0.8, 1.0, 1.2]:
                    for w2 in [0.8, 1.0, 1.2]:
                        weights = np.array([w0, w1, w2])
                        # Apply weights to probabilities
                        weighted_proba = oof_proba * weights
                        # Predict labels
                        preds = np.argmax(weighted_proba, axis=1)
                        # Calculate accuracy
                        acc = np.mean(preds == y)
                        if acc > best_acc:
                            best_acc = acc
                            best_weights = weights
            
            self.class_weights_ = best_weights
        else:
            self.class_weights_ = np.ones(self.estimator.classes_.shape[0])

        # 2. Fit a clone of the estimator on all of X
        # Note: self.estimator is the unfitted pipeline passed in __init__.
        # We need to fit it on the full training data X, y.
        self.estimator.fit(X, y)
        return self

    def predict_proba(self, X):
        # Get probabilities from the fitted estimator
        proba = self.estimator.predict_proba(X)
        # Apply the tuned weights
        weighted_proba = proba * self.class_weights_
        # Normalize to ensure it sums to 1
        weighted_proba = weighted_proba / weighted_proba.sum(axis=1, keepdims=True)
        return weighted_proba

    def predict(self, X):
        # Use the tuned rule (argmax of weighted probabilities)
        proba = self.predict_proba(X)
        return self.estimator.classes_[np.argmax(proba, axis=1)]
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.ensemble import RandomForestClassifier

# Re-define the pipeline construction logic to match the previous working code structure
# Note: The variables categorical_cols and numerical_cols are assumed to be available from the FEATURE_ENGINEERING section.
# However, since we cannot modify other sections, we must assume they are in scope or re-derive them if necessary.
# The prompt says "Keep the existing pipeline exactly as it is inside the wrapper".
# The existing pipeline definition is in HYPERPARAMETERS_START.
# We need to construct the pipeline object first, then wrap it.

if 'categorical_cols' in locals() and 'numerical_cols' in locals():
    if categorical_cols:
        ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
        preprocessor = ColumnTransformer(
            transformers=[
                ('cat', ohe, categorical_cols),
                ('num', 'passthrough', numerical_cols)
            ],
            remainder='drop'
        )
    else:
        preprocessor = 'passthrough'

    if categorical_cols:
        base_pipeline = ImbPipeline([
            ('preprocessor', preprocessor),
            ('sampler_over', SMOTE(random_state=42, k_neighbors=2)),
            ('sampler_under', RandomUnderSampler(random_state=42)),
            ('classifier', RandomForestClassifier(n_estimators=200, max_depth=None, min_samples_split=5, min_samples_leaf=2, n_jobs=-1, random_state=42, class_weight='balanced'))
        ])
    else:
        base_pipeline = ImbPipeline([
            ('sampler_over', SMOTE(random_state=42, k_neighbors=2)),
            ('sampler_under', RandomUnderSampler(random_state=42)),
            ('classifier', RandomForestClassifier(n_estimators=200, max_depth=None, min_samples_split=5, min_samples_leaf=2, n_jobs=-1, random_state=42, class_weight='balanced'))
        ])
else:
    # Fallback if cols are not defined in this scope (though they should be from previous section)
    # This case is unlikely given the flow, but safe to include.
    base_pipeline = ImbPipeline([
        ('sampler_over', SMOTE(random_state=42, k_neighbors=2)),
        ('sampler_under', RandomUnderSampler(random_state=42)),
        ('classifier', RandomForestClassifier(n_estimators=200, max_depth=None, min_samples_split=5, min_samples_leaf=2, n_jobs=-1, random_state=42, class_weight='balanced'))
    ])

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