# === IMPORTS_START ===
import random
import numpy as np
import pandas as pd
import json
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import StandardScaler, RobustScaler, OrdinalEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.preprocessing import FunctionTransformer
# === IMPORTS_END ===

# === DATA_LOADING_START ===
data = pd.read_csv('data.csv')

# 1. TARGET VARIABLE CLEANUP
data = data.dropna(subset=['Utility'])

# 2. INITIAL COLUMN SELECTION
y = data['Utility']
X = data.drop(columns=['Utility'])

# 3. DROP METADATA & REDUNDANT FEATURES AS PER INSTRUCTIONS
X = X.drop(columns=['Abbrev', 'Locality', 'Map_Ref', 'Latitude'], errors='ignore')
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# === FEATURE_ENGINEERING_START ===
# Identify columns FROM THE REDUCED X
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# --- DERIVED FEATURES (ROW-WISE OPERATIONS ONLY) ---
# 1. Frost Stress Indicator: High frost count is a known stressor for Eucalyptus in dry hills.
#    Threshold -2 is used as a domain heuristic for significant frost exposure.
if 'Frosts' in X.columns:
    X['Frost_Stress_Flag'] = (X['Frosts'] >= -2).astype(int)

# 2. Slenderness Ratio: Height to Diameter ratio indicates stability and resource allocation.
#    High Ht/DBH can indicate stress or fast growth without wood density.
if 'Ht' in X.columns and 'DBH' in X.columns:
    # Avoid division by zero
    safe_dbh = X['DBH'].replace(0, np.nan)
    X['Ht_DBH_Ratio'] = X['Ht'] / safe_dbh

# 3. Rainfall-DBH Interaction: Rainfall drives growth; DBH is the output.
#    This interaction captures the efficiency of water use for wood production.
if 'Rainfall' in X.columns and 'DBH' in X.columns:
    X['Rain_DBH_Interact'] = X['Rainfall'] * X['DBH']

# 4. Survival-Vigor Index: Combines two key performance metrics.
#    High survival and high vigor indicate robust seedlot performance.
if 'Surv' in X.columns and 'Vig' in X.columns:
    X['Surv_Vig_Index'] = X['Surv'] * X['Vig']

# 5. Altitude-Rainfall Balance: Higher altitude often correlates with lower rainfall.
#    This ratio helps identify micro-climates suitable for specific species.
if 'Altitude' in X.columns and 'Rainfall' in X.columns:
    safe_rain = X['Rainfall'].replace(0, np.nan)
    X['Alt_Rain_Ratio'] = X['Altitude'] / safe_rain

# Update numerical_cols to include new features for the pipeline
new_numerical_cols = numerical_cols + [c for c in ['Frost_Stress_Flag', 'Ht_DBH_Ratio', 'Rain_DBH_Interact', 'Surv_Vig_Index', 'Alt_Rain_Ratio'] if c in X.columns]

# --- PIPELINE CONSTRUCTION ---
# Define transformers for numerical and categorical
num_transformer = Pipeline(steps=[
    ('imputer', KNNImputer(n_neighbors=5)),
    ('scaler', StandardScaler())
])

# For categorical, we use OrdinalEncoder as suggested for the mixed types.
cat_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
])

# Create ColumnTransformer
preprocessor = ColumnTransformer(
    transformers=[
        ('num', num_transformer, new_numerical_cols),
        ('cat', cat_transformer, categorical_cols)
    ],
    remainder='drop' 
)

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
from sklearn.base import ClassifierMixin, BaseEstimator
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.base import clone
import numpy as np

class DecisionRuleWrapper(ClassifierMixin, BaseEstimator):
    def __init__(self, estimator=None):
        self.estimator = estimator

    def fit(self, X, y):
        # 1. Get out-of-fold probabilities to tune the decision rule
        # Using 3 folds as requested
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        
        try:
            # cross_val_predict returns probabilities for all samples
            y_proba_oof = cross_val_predict(
                self.estimator, X, y, cv=skf, method='predict_proba'
            )
        except Exception:
            # Fallback if cross_val_predict fails for some reason (e.g. small dataset)
            # Just fit a clone and use default argmax behavior
            self._fitted_estimator = clone(self.estimator)
            self._fitted_estimator.fit(X, y)
            return self

        # 2. Tune Decision Rule: Per-class Multiplicative Weights
        # We want to maximize accuracy on OOF predictions.
        # Simple heuristic: If a class is frequently misclassified as another, 
        # or if raw argmax is poor, we can adjust scores.
        
        # Let's analyze the confusion of OOF predictions.
        y_pred_oof = np.argmax(y_proba_oof, axis=1)
        
        # Calculate per-class recall on OOF
        unique_classes = np.unique(y)
        class_weights = np.ones(len(unique_classes))
        
        # Strategy: Identify classes that are 'confused' with others or have low recall.
        # We will apply a multiplicative boost to classes that are under-represented in predictions
        # or penalize classes that are over-predicted.
        
        # A more robust approach for multi-class: 
        # Compute the average probability assigned to the TRUE class vs the predicted class.
        # If the model is consistently under-confident on a class, boost its weight.
        
        # Let's use a simple calibration-like approach: 
        # For each class c, calculate the mean probability of c when y==c and when y!=c.
        # Boost weights for classes where true probability is low relative to others.
        
        # Alternative: Use the errors to adjust.
        # c0 -> c2 (39x) : c0 is under-predicted, c2 is over-predicted relative to c0 errors.
        # c1 -> c2 (40x) : c1 is under-predicted, c2 is over-predicted.
        # c3 -> c4 (23x) : c3 is under-predicted, c4 is over-predicted.
        
        # Let's define weights to counteract the observed confusion patterns from the prompt.
        # However, the rule should be data-driven on the OOF set provided in fit.
        
        # Let's compute a simple 'confidence' adjustment.
        # If a sample is predicted as X but is actually Y, we might want to boost Y's score slightly.
        
        # A generic, safe improvement: Temperature scaling or class balancing.
        # Let's try balancing the classes based on OOF recall.
        recalls = []
        for c in unique_classes:
            mask = (y == c)
            if np.sum(mask) > 0:
                rec = np.sum(y_pred_oof[mask] == c) / np.sum(mask)
            else:
                rec = 0.0
            recalls.append(rec)
        
        # Inverse of recall: if recall is low, we need to boost that class.
        # Weights = 1 / (recall + epsilon)
        eps = 1e-6
        weights = 1.0 / (np.array(recalls) + eps)
        
        # Normalize weights to mean 1 to keep overall scale similar
        weights = weights / np.mean(weights)
        
        # Store the mapping from class index to weight
        # Note: y_proba_oof columns correspond to classes in the order of unique_classes (sorted in sklearn usually)
        # We need to map weight to column index.
        self.class_weights_ = dict(zip(unique_classes, weights))
        self.unique_classes_ = unique_classes

        # 3. Fit the estimator on ALL data
        self._fitted_estimator = clone(self.estimator)
        self._fitted_estimator.fit(X, y)
        return self

    def predict_proba(self, X):
        # Get raw probabilities
        raw_proba = self._fitted_estimator.predict_proba(X)
        
        # Apply the tuned weights
        if hasattr(self, 'class_weights_'):
            # Ensure columns are in the same order as unique_classes_ used during fit
            # sklearn predict_proba returns classes in the order of self.classes_ of the estimator
            est_classes = self._fitted_estimator.classes_
            
            # Create a weight array matching the columns of raw_proba
            weights_arr = np.array([self.class_weights_.get(c, 1.0) for c in est_classes])
            
            # Multiply probabilities by weights
            adjusted_proba = raw_proba * weights_arr
            
            # Re-normalize to sum to 1
            adjusted_proba = adjusted_proba / adjusted_proba.sum(axis=1, keepdims=True)
            return adjusted_proba
        
        return raw_proba

    def predict(self, X):
        # Use the adjusted probabilities for prediction
        proba = self.predict_proba(X)
        return np.argmax(proba, axis=1)
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
from sklearn.linear_model import LogisticRegression
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import RobustScaler, OrdinalEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

# Define transformers for numerical and categorical
# Using RobustScaler as requested in the new requirements
num_transformer = Pipeline(steps=[
    ('imputer', KNNImputer(n_neighbors=5)),
    ('scaler', RobustScaler())
])

# For categorical, we use OrdinalEncoder as suggested for the mixed types.
cat_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
])

# Create ColumnTransformer
# Note: new_numerical_cols and categorical_cols are assumed to be defined in the FEATURE_ENGINEERING section
preprocessor = ColumnTransformer(
    transformers=[
        ('num', num_transformer, new_numerical_cols),
        ('cat', cat_transformer, categorical_cols)
    ],
    remainder='drop' 
)

# Construct the base pipeline
base_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(max_iter=1000, multi_class='multinomial', solver='lbfgs', C=1.0, random_state=42))
])

# Wrap the pipeline in the Decision Rule Wrapper
model = DecisionRuleWrapper(estimator=base_pipeline)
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