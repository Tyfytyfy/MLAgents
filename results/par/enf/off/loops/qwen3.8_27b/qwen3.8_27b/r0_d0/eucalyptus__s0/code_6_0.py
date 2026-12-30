# === IMPORTS_START ===
import random
import pandas as pd
import numpy as np
import json
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import StandardScaler, OrdinalEncoder, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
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

# Encode target to integers if it is categorical (object/category)
if y_dtype_check := data['Utility'].dtype.kind in ('O', 'U', 'S'):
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
# Note: Feature engineering (imputation, scaling, encoding) is encapsulated within the Pipeline below
# to prevent data leakage and ensure proper refitting during cross-validation folds.
# The raw X and y DataFrames remain untransformed here as required by the framework protocol.

# Identify columns for imputation strategies
num_cols_to_impute = [col for col in numerical_cols if col in X.columns]
cat_cols_to_impute = [col for col in categorical_cols if col in X.columns]

# Identify performance columns likely to have missingness (based on profile)
# We will apply KNNImputer to all numerical columns as per instructions
# and SimpleImputer to categorical columns.

# No standalone fit_transform is performed here to comply with MANDATORY PIPELINE RULE.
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
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.ensemble import VotingClassifier, ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
import numpy as np
import random

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

class Wrapper(BaseEstimator, ClassifierMixin):
    def __init__(self, estimator=None, n_folds=3, random_state=42):
        self.estimator = estimator
        self.n_folds = n_folds
        self.random_state = random_state
        self.class_weight_ = None
        self.classifier_ = None
        self.classes_ = None

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        n_classes = len(self.classes_)
        
        # Step 1: Tune decision rule (class weights) using Out-of-Fold predictions
        # We use cross_val_predict to get OOF probabilities for the training set.
        # This ensures no row scores itself during the tuning phase.
        try:
            skf = StratifiedKFold(n_splits=self.n_folds, shuffle=True, random_state=self.random_state)
            # Use the estimator provided to the wrapper for OOF prediction
            oof_proba = cross_val_predict(
                self.estimator, 
                X, 
                y, 
                cv=skf, 
                method='predict_proba', 
                n_jobs=-1
            )
            
            # Initialize weights to 1.0
            weights = np.ones(n_classes)
            
            # Simple heuristic optimization: 
            # We want to boost weights for classes that are currently under-predicted (low recall) 
            # or penalize those over-predicted. 
            # However, a more robust approach for 'soft' voting correction is to adjust 
            # the probability scores before argmax. 
            # 
            # Let's calculate the empirical accuracy per class using the OOF predictions 
            # with standard argmax first.
            oof_pred_argmax = np.argmax(oof_proba, axis=1)
            
            # Calculate per-class recall on OOF set to guide weighting
            recalls = np.zeros(n_classes)
            supports = np.zeros(n_classes)
            for i, cls in enumerate(self.classes_):
                mask_true = (y == cls)
                supports[i] = np.sum(mask_true)
                if supports[i] > 0:
                    # Predicted as this class
                    pred_as_cls = (oof_pred_argmax == cls)
                    tp = np.sum(mask_true & pred_as_cls)
                    recalls[i] = tp / supports[i]
            
            # Adjust weights: inverse of recall (higher weight for lower recall classes) 
            # But we must be careful not to over-correct. 
            # A common technique is to multiply probabilities by a factor derived from class imbalance or performance.
            # Here, we use a simple multiplicative correction based on the deviation from expected probability.
            # 
            # Alternative Strategy: 
            # Fit a simple linear model (or just use the OOF stats) to determine 
            # class-specific multipliers.
            # Let's use a simple iterative adjustment: 
            # weight_i = 1.0 / (recall_i + epsilon) 
            # This boosts underperforming classes.
            
            epsilon = 1e-6
            self.class_weight_ = 1.0 / (recalls + epsilon)
            
            # Normalize weights to mean 1 to keep scale consistent
            self.class_weight_ = self.class_weight_ / np.mean(self.class_weight_)
            
            # Clip extreme weights to prevent instability
            self.class_weight_ = np.clip(self.class_weight_, 0.5, 2.0)
            
        except Exception:
            # Fallback if cross_val_predict fails (e.g. too few samples)
            self.class_weight_ = np.ones(n_classes)

        # Step 2: Fit the actual estimator on the full training data
        # Clone is handled by sklearn internally when we call fit on the pipeline,
        # but here we are wrapping an existing estimator object.
        # We must fit the estimator stored in self.estimator.
        self.estimator.fit(X, y)
        self.classifier_ = self.estimator
        
        return self

    def predict_proba(self, X):
        # Get probabilities from the fitted estimator
        proba = self.classifier_.predict_proba(X)
        
        # Apply the tuned decision rule (multiplicative weights)
        # Ensure class order matches
        if hasattr(self.classifier_, 'classes_'):
            # Map weights to the correct columns if classes are not in order
            class_map = {cls: idx for idx, cls in enumerate(self.classifier_.classes_)}
            adjusted_weights = np.zeros(proba.shape[1])
            for i, cls in enumerate(self.classes_):
                if cls in class_map:
                    adjusted_weights[class_map[cls]] = self.class_weight_[i]
            # Handle missing classes (should not happen usually)
            for i in range(proba.shape[1]):
                if adjusted_weights[i] == 0:
                    adjusted_weights[i] = 1.0
            
            weighted_proba = proba * adjusted_weights
            # Re-normalize to sum to 1
            weighted_proba = weighted_proba / np.sum(weighted_proba, axis=1, keepdims=True)
            return weighted_proba
        else:
            # Fallback standard order
            weighted_proba = proba * self.class_weight_
            weighted_proba = weighted_proba / np.sum(weighted_proba, axis=1, keepdims=True)
            return weighted_proba

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline as Pipe
from sklearn.ensemble import VotingClassifier
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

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
# Note: GradientBoostingClassifier does not support n_jobs parameter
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
base_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', ensemble_clf)
])

# Wrap the pipeline with the decision rule wrapper
model = Wrapper(estimator=base_pipeline, n_folds=3, random_state=42)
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