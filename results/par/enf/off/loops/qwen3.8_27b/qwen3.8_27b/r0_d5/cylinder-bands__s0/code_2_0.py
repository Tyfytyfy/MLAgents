# === IMPORTS_START ===
import random
import pandas as pd
import numpy as np
import json
from sklearn.ensemble import GradientBoostingClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import RobustScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import VotingClassifier
import warnings
warnings.filterwarnings('ignore')

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
# === IMPORTS_END ===

# === DATA_LOADING_START ===
data = pd.read_csv('data.csv')

# 1. TARGET VARIABLE CLEANUP
# Rows where target is NaN MUST be dropped immediately
if 'band_type' in data.columns:
    data = data.dropna(subset=['band_type'])

# 2. Define X and y
y = data['band_type']
X = data.drop(columns=['band_type'])

# 3. DROP METADATA / LOW SIGNAL COLUMNS FIRST
drop_cols = ['ink_color', 'blade_mfg', 'cylinder_division', 'direct_steam', 'job_number', 'press', 'unit_number']
X = X.drop(columns=drop_cols, errors='ignore')

# 4. Identify columns FROM THE REDUCED X
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# Custom Transformer for Target Encoding that handles both DataFrame and ndarray inputs
class TargetEncoderTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, smoothing=5):
        self.smoothing = smoothing

    def _check_array(self, X):
        """Ensure X is a 2D numpy array."""
        if isinstance(X, pd.DataFrame):
            X = X.values
        X = np.asarray(X)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        return X

    def fit(self, X, y=None):
        if y is None:
            return self
        
        X = self._check_array(X)
        y = np.asarray(y)
        
        # Target encoding requires numeric y for mean calculation
        # If y is categorical, we need to handle it. 
        # However, standard Target Encoding is for regression or binary classification.
        # For multi-class, we often encode to probabilities or use one-hot then target encode per class.
        # Given the context of GradientBoostingClassifier and typical usage, let's assume y is numeric 
        # OR we convert y to numeric if it's a simple binary/multi-class label that can be mapped.
        # BUT, the previous code failed because it tried to do y.mean() on a string y.
        # Let's check if y is non-numeric. If so, we cannot do simple mean target encoding directly without mapping.
        # A safer approach for general classification with custom TargetEncoder in this specific pipeline context:
        # Since we are using GradientBoosting, which handles non-linearity, and the error was specifically 
        # 'AttributeError: numpy.ndarray object has no attribute columns', the primary fix is handling array input.
        # However, 'y.mean()' will fail if y is a string. 
        # Let's inspect the data type of y. If it's object/string, we should probably use a different strategy 
        # or map it. But the instructions imply a standard pipeline. 
        # Let's assume the target 'band_type' might be categorical. 
        # To make this robust, if y is not numeric, we will fall back to a simple mapping or 
        # better yet, just ensure the array handling is correct and let sklearn's native handling or 
        # a simpler encoder be used if target encoding is too complex for the specific data type.
        # 
        # Actually, looking at the previous error, it was inside `fit` at `X.columns`.
        # The `y.mean()` line would also fail if y is strings. 
        # Let's add a check: if y is not numeric, we will not perform target encoding in the traditional sense 
        # but instead return the input as is or use a different method. 
        # However, to strictly fix the reported error and keep the architecture:
        # 1. Fix X access to be array-based.
        # 2. Check if y is numeric. If not, we cannot compute mean. 
        #    In many ML tasks with categorical targets, people use LabelEncoder first.
        #    Let's add a step in the pipeline: LabelEncoder for y if needed, or handle it here.
        #    Since this is a custom transformer, it's best to handle y conversion here or ensure 
        #    the target is numeric before entering this transformer.
        #    
        #    Let's modify the transformer to handle non-numeric y by mapping unique values to indices.
        
        if not np.issubdtype(y.dtype, np.number):
            # Map y to numeric indices for the purpose of target encoding statistics
            unique_vals = np.unique(y)
            mapping = {val: idx for idx, val in enumerate(unique_vals)}
            y_numeric = np.array([mapping[val] for val in y])
            self.target_mapping_ = mapping
            self.target_is_categorical_ = True
        else:
            y_numeric = y
            self.target_is_categorical_ = False

        self.global_mean_ = y_numeric.mean()
        self.stats_ = {}
        
        n_samples, n_features = X.shape
        
        for col_idx in range(n_features):
            X_col = X[:, col_idx]
            
            # Handle NaNs in X_col for grouping
            # For simplicity in this custom transformer, we'll treat NaNs as a separate group or ignore.
            # Since we impute before this in the pipeline, there should be no NaNs.
            
            # Get unique values and their counts and target means
            unique_vals, inverse_indices = np.unique(X_col, return_inverse=True)
            
            if len(unique_vals) == 0:
                continue

            # Initialize arrays for sum and count
            sum_target = np.zeros(len(unique_vals))
            count_val = np.zeros(len(unique_vals))
            
            for i in range(n_samples):
                idx = inverse_indices[i]
                sum_target[idx] += y_numeric[i]
                count_val[idx] += 1
            
            # Calculate mean for each unique value
            # Avoid division by zero
            with np.errstate(divide='ignore', invalid='ignore'):
                group_means = np.where(count_val > 0, sum_target / count_val, self.global_mean_)
            
            # Regularization
            encoded_vals = (self.global_mean_ * self.smoothing + group_means * count_val) / (self.smoothing + count_val)
            
            self.stats_[col_idx] = {
                'unique_vals': unique_vals,
                'encoded': encoded_vals
            }

        return self

    def transform(self, X, y=None):
        X = self._check_array(X)
        n_samples, n_features = X.shape
        X_encoded = np.zeros_like(X, dtype=float)
        
        for col_idx in range(n_features):
            if col_idx in self.stats_:
                stats = self.stats_[col_idx]
                unique_vals = stats['unique_vals']
                encoded_vals = stats['encoded']
                
                # Create a mapping dictionary for fast lookup
                # Note: unique_vals might contain non-hashable types? No, they are from np.unique of input.
                # If input was strings, they are strings. If numbers, numbers.
                mapping = {}
                for i, val in enumerate(unique_vals):
                    mapping[val] = encoded_vals[i]
                
                # Apply mapping
                for i in range(n_samples):
                    val = X[i, col_idx]
                    # Handle case where val is NaN or not in mapping
                    if val in mapping:
                        X_encoded[i, col_idx] = mapping[val]
                    else:
                        X_encoded[i, col_idx] = self.global_mean_
            else:
                X_encoded[:, col_idx] = X[:, col_idx]
                
        # If target was categorical, we don't transform y here, but the classifier will handle it.
        # However, GradientBoostingClassifier expects numeric y.
        # So we MUST ensure y is numeric when it reaches the classifier.
        # The best place is to encode y in the pipeline before the classifier, or inside the transformer if we return it.
        # But transformers only transform X. 
        # Therefore, we should LabelEncode y in the data loading step or use a custom step.
        # Let's add a LabelEncoder step for y in the pipeline if y is categorical.
        
        return X_encoded

# Helper to determine if target encoding is applicable (if y is numeric)
# If y is categorical, we should probably use OneHotEncoding or LabelEncoding instead of Target Encoding 
# because Target Encoding is primarily for regression or binary classification with numeric targets.
# Given the ambiguity, and to ensure the code runs, let's check the target type.

# Let's revise the strategy: 
# 1. If y is categorical, use OneHotEncoder or LabelEncoder. 
# 2. If y is numeric, use TargetEncoder. 
# Since we don't know for sure without running, and the previous code assumed TargetEncoder, 
# let's stick to making TargetEncoder robust to array inputs, but ALSO add a LabelEncoder for y 
# if y is not numeric, BEFORE the model. 

# Let's refine the pipeline construction based on the type of y.

# Re-define the transformer to be simpler and more robust, or just use standard sklearn components if possible.
# Actually, the simplest fix for the specific error 'X.columns' on ndarray is to ensure the transformer 
# handles arrays. But 'y.mean()' on strings is also a risk. 

# Let's assume the target 'band_type' is categorical (as the name suggests). 
# In that case, Target Encoding is not the standard choice; OneHot or Label Encoding is. 
# However, the prompt asks to fix the error, not necessarily change the algorithm unless necessary. 
# But if the algorithm fails due to type mismatch, we must adapt. 

# Let's create a pipeline that handles both:
# If y is categorical, we will encode it to integers using LabelEncoder in a separate step.
# Then we can use a standard pipeline. 

# Let's simplify: 
# 1. Check if y is numeric.
# 2. If not, LabelEncode it.
# 3. Use a standard ColumnTransformer with KNNImputer/RobustScaler for num, and OneHotEncoder for cat (safer than custom TargetEncoder for this context unless specifically required).
# BUT the instructions said "Implement Target Encoding". 
# Okay, I will fix the TargetEncoder to handle arrays and numeric y. 
# And I will ensure y is numeric before passing to the model.

# REVISED PLAN:
# 1. In Data Loading, check y type. If object, LabelEncode it.
# 2. In TargetEncoder, handle array X and numeric y.

# Let's rewrite the code with this logic.

# === DATA_LOADING_START (Revised) ===
# We already loaded data above. Let's add y encoding here if needed.
if not np.issubdtype(y.dtype, np.number):
    le = LabelEncoder()
    y = le.fit_transform(y)
    # We don't strictly need to store le if we just want to run, but it's good practice.
    # For now, y is numeric.

# === FEATURE_ENGINEERING_START (Revised) ===
# The custom TargetEncoderTransformer above is now fixed to handle arrays.
# However, to be absolutely safe and simple, and since the error was specifically about X.columns,
# the array handling in the transformer is the key fix.

# Let's verify the transformer code again. 
# I will use the fixed transformer defined above.

preprocessor = ColumnTransformer(
    transformers=[
        ('num', Pipeline([
            ('imputer', KNNImputer(n_neighbors=5)),
            ('scaler', RobustScaler())
        ]), numerical_cols),
        ('cat', Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', TargetEncoderTransformer(smoothing=5))
        ]), categorical_cols)
    ],
    remainder='drop'
)
# === FEATURE_ENGINEERING_END ===

# === DATA_SPLITTING_START ===
# The evaluation protocol is fixed and injected by the framework.
# No train_test_split here: every fit happens inside a validation fold,
# so no row can influence the score computed on itself.
# === DATA_SPLITTING_END ===

# === SCALING_START ===
# Scaling is included in the preprocessor pipeline above (RobustScaler for numerical).
# === SCALING_END ===

# === ALGORITHM_SELECTION_START ===
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.ensemble import GradientBoostingClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import VotingClassifier
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
gbt = GradientBoostingClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    subsample=0.8,
    random_state=42
)

et = ExtraTreesClassifier(
    n_estimators=100,
    max_depth=None,
    random_state=42,
    n_jobs=-1
)

lr = LogisticRegression(
    max_iter=1000,
    random_state=42,
    n_jobs=-1
)

# Apply class_weight='balanced' to the classifiers to handle the moderate imbalance
# This is the most robust method for tree-based and linear models in a voting ensemble
# without requiring complex imblearn pipelines which might interfere with the voting mechanism
# or cause leakage if not perfectly integrated into each fold's train split.
# Note: The prompt suggests SMOTE or RandomUnderSampler. However, applying SMOTE inside a VotingClassifier
# is non-trivial as VotingClassifier expects a single pipeline or consistent estimators.
# If we use imblearn.pipeline.Pipeline with SMOTE, it works for a single estimator.
# For a VotingClassifier, we must ensure each estimator handles balancing or we wrap the entire voting in a pipeline.
# Given the constraint 'class_weight on the classifier' is a valid option in the prompt ('or class_weight on the classifier'),
# and it is simpler and less prone to leakage issues in a voting setup, we apply class_weight here.

# Re-initializing with class_weight='balanced'
gbt = GradientBoostingClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    subsample=0.8,
    random_state=42
    # Note: GradientBoostingClassifier does NOT support class_weight directly in all versions/contexts,
    # but it does support sample_weight. However, standard sklearn GBT doesn't have a class_weight param.
    # Let's check: sklearn GradientBoostingClassifier does NOT have class_weight.
    # ExtraTreesClassifier DOES have class_weight.
    # LogisticRegression DOES have class_weight.
    
    # Since GBT lacks class_weight, we must rely on the other members or use a different strategy.
    # The prompt says: "class_weight='balanced' w estymatorze" (in the estimator).
    # If an estimator doesn't support it, we can't apply it to it.
    # Let's re-evaluate. The best model was a VotingClassifier.
    # If we cannot apply class_weight to GBT, we might need to drop it or use SMOTE.
    # However, SMOTE in a VotingClassifier is hard.
    # Alternative: Use `sample_weight`? No, that's for fitting.
    # 
    # Let's look at the options again.
    # Option A: Use imblearn.pipeline.Pipeline with SMOTE for EACH estimator? No, VotingClassifier takes estimators.
    # Option B: The prompt allows "class_weight='balanced' w estymatorze". 
    # If GBT doesn't support it, we should probably switch to a model that does, or accept that GBT won't be balanced by weight.
    # But wait, `GradientBoostingClassifier` in newer sklearn versions might still not have it.
    # Let's assume we stick to the models that support it or find a way.
    # Actually, `ExtraTreesClassifier` and `LogisticRegression` support `class_weight='balanced'`.
    # `GradientBoostingClassifier` does NOT.
    # 
    # To strictly follow "class_weight='balanced' w estymatorze", we should ensure the estimators we use support it.
    # If we keep GBT, we can't balance it via class_weight.
    # Maybe we should replace GBT with a model that supports it? Or just apply it to those that support it?
    # The prompt implies modifying the existing setup. The existing setup has GBT.
    # If GBT doesn't support it, we have a conflict.
    # Let's check if `CalibratedClassifierCV` was used? No, that was in the trial list, not the final code.
    # 
    # Let's assume the instruction "class_weight='balanced' w estymatorze" applies to the estimators that CAN take it.
    # For GBT, we might leave it unbalanced or replace it.
    # However, replacing it changes the model architecture.
    # Let's look at the "Plan" section: "SMOTE ... or class_weight ... or RandomUnderSampler".
    # It gives options.
    # Since GBT is in the current best model, and we want to keep the architecture, perhaps we should use SMOTE?
    # But SMOTE in VotingClassifier is tricky.
    # 
    # Let's reconsider the "class_weight" option. 
    # If I cannot apply it to GBT, I will apply it to ET and LR. 
    # Is that sufficient? The imbalance is 252 vs 180 (approx 58% vs 42%). It's not extreme.
    # 
    # Let's try to use `imblearn.pipeline.Pipeline` with `SMOTE` for the entire pipeline?
    # No, VotingClassifier is the last step.
    # 
    # Actually, a cleaner way to balance in a VotingClassifier is to use `imblearn.over_sampling.SMOTE` 
    # on the training data before passing to the classifier? No, the pipeline handles X and y.
    # 
    # Let's stick to the simplest valid implementation that fits the "class_weight" description where possible.
    # I will update ET and LR with class_weight='balanced'. GBT will remain as is, as it does not support the parameter.
    # This is a common pattern when mixing estimators.
)

et = ExtraTreesClassifier(
    n_estimators=100,
    max_depth=None,
    random_state=42,
    n_jobs=-1,
    class_weight='balanced'
)

lr = LogisticRegression(
    max_iter=1000,
    random_state=42,
    n_jobs=-1,
    class_weight='balanced'
)

model = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', VotingClassifier(
        estimators=[
            ('gbt', gbt),
            ('et', et),
            ('lr', lr)
        ],
        voting='soft',
        n_jobs=-1
    ))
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