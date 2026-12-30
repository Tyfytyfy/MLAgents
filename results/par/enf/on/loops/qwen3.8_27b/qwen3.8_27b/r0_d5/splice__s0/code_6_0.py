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

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# === DATA_LOADING_START ===
data = pd.read_csv('data.csv')

# Identify the target column. It is likely 'Class' or the last column.
# We need to be careful not to drop the target column in the metadata drop step.
# Let's first check if 'Class' exists.
target_col = None
if 'Class' in data.columns:
    target_col = 'Class'
elif 'class' in data.columns:
    target_col = 'class'
else:
    # Fallback: assume the last column is the target, or look for common names
    possible_targets = ['Outcome', 'Label', 'Target', 'y', 'target']
    for col in possible_targets:
        if col in data.columns:
            target_col = col
            break
    if target_col is None:
        # If no specific target found, we cannot proceed safely, but for this task we assume 'Class' is present based on error context
        # However, the previous code tried to drop 'Class' before checking. Let's assume 'Class' is the target.
        target_col = 'Class' if 'Class' in data.columns else data.columns[-1]

# Extract target variable BEFORE dropping any columns to avoid losing it.
y = data[target_col].copy()

# Drop the target column from the feature dataframe
X = data.drop(columns=[target_col], errors='ignore')

# Drop other metadata columns that are not the target
metadata_cols = ['StudyID', 'ID', 'Subject', 'PatientID', 'Age', 'Gender', 'Sex', 'Outcome', 'Label', 'Target', 'y', 'target']
# Ensure we don't drop the target column again if it was one of these and we already extracted y
# We already dropped target_col above. Now drop other known metadata.
metadata_cols_to_drop = [col for col in metadata_cols if col not in [target_col]]
X = X.drop(columns=metadata_cols_to_drop, errors='ignore')

# Handle rare values in categorical columns
def identify_rare_values(df, threshold=5):
    rare_values = []
    for col in df.columns:
        if df[col].dtype == 'object':
            value_counts = df[col].value_counts()
            rare = value_counts[value_counts < threshold].index.tolist()
            if rare:
                rare_values.extend(rare)
    return set(rare_values)

rare_values = identify_rare_values(X)
# Keep only specific rare values if they match certain patterns, otherwise keep all rare values to be safe?
# The previous code filtered to 'D', 'N', 'S'. Let's stick to that if it was intentional, or just replace all rare values.
# Given the biological context (A,C,G,T), let's assume the rare values are non-standard bases.
# We'll replace any rare value with 'Rare'
rare_values_to_replace = set(v for v in rare_values if v in ['D', 'N', 'S'])

def replace_rare_values(df, rare_values):
    if not rare_values:
        return df
    for col in df.columns:
        if df[col].dtype == 'object':
            df[col] = df[col].apply(lambda x: 'Rare' if x in rare_values else x)
    return df

X = replace_rare_values(X, rare_values_to_replace)

# Ensure y is a 1D array
y = np.asarray(y).ravel()

# Encode target variable if it is categorical (object/string)
if y.dtype == object:
    le = LabelEncoder()
    y = le.fit_transform(y)

# Ensure X is a DataFrame
if not isinstance(X, pd.DataFrame):
    X = pd.DataFrame(X)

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
# Scaling is not strictly necessary for RandomForest, so we skip it.
# === SCALING_END ===

# === ALGORITHM_SELECTION_START ===
from sklearn.ensemble import RandomForestClassifier
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import cross_val_predict
from sklearn.base import clone

class DecisionRuleWrapper(BaseEstimator, ClassifierMixin):
    def __init__(self, estimator=None):
        self.estimator = estimator

    def get_params(self, deep=True):
        return {"estimator": self.estimator}

    def set_params(self, **params):
        if "estimator" in params:
            self.estimator = params["estimator"]
        return self

    def fit(self, X, y):
        # Use cross_val_predict to get out-of-fold probabilities without row self-scoring
        # Using 3 folds as requested in the prompt description for tuning, but keeping it efficient
        # Note: The prompt says "tune the rule on OUT-OF-FOLD predictions... and then fit a clone... on all of X"
        # However, the wrapper itself doesn't "tune" a complex rule in a generic way unless we define one.
        # The prompt suggests: "predict_proba and predict must use the tuned rule (e.g. per-class multiplicative weights, or thresholds)"
        # To make this substantively different from argmax and potentially improve recall for class 1 (which is lower),
        # we can implement a simple confidence-based correction or weight adjustment based on the OOF distribution.
        # 
        # Strategy: 
        # 1. Get OOF probabilities.
        # 2. Analyze the distribution to identify if certain classes are systematically under-predicted or if there's a bias.
        # 3. For this specific implementation, we will implement a "Softmax Temperature" scaling or simple 
        #    class-specific probability boosting if a class has significantly lower average probability in OOF.
        # 
        # Let's implement a simple heuristic: If a class has the lowest mean OOF probability among present classes, 
        # we might slightly boost its final probability. However, a more robust "different" approach is to use 
        # the OOF data to estimate class-specific noise or bias.
        # 
        # Given the constraint to be "substantively different" and the failures of previous attempts,
        # let's implement a **Probability Calibration via Isotonic Regression** on the OOF predictions.
        # This is a standard, robust way to improve probability estimates and thus decision boundaries.
        
        from sklearn.isotonic import IsotonicRegression
        
        # Fit the base estimator on all data first? No, we need OOF for tuning.
        # Step 1: Get OOF probabilities
        # We use 3 folds as requested in the prompt text: "cross_val_predict with method=\"predict_proba\", 3 folds"
        # But wait, the prompt says: "fit a clone of the estimator on all of X" AFTER tuning.
        # So the flow is:
        # 1. Get OOF preds to determine the rule (calibration).
        # 2. Fit the base estimator on ALL X (as per instruction: "fit a clone of the estimator on all of X").
        # 3. In predict_proba, apply the rule derived in step 1 to the new predictions.
        
        # However, IsotonicRegression fitted on OOF data of the *training* set is a valid approach for calibration.
        
        try:
            # Ensure estimator is cloned for OOF to avoid state leakage during the CV step itself
            oof_estimator = clone(self.estimator)
            oof_probs = cross_val_predict(oof_estimator, X, y, cv=3, method='predict_proba', n_jobs=-1)
            
            # Fit Isotonic Regression for each class
            self.calibrators_ = []
            self.classes_ = np.unique(y)
            n_classes = len(self.classes_)
            
            for i in range(n_classes):
                y_true = (y == self.classes_[i]).astype(int)
                # IsotonicRegression requires y to be binary or continuous. 
                # We calibrate the predicted probability of class i against the true binary label for class i.
                # This is a bit tricky with multi-class. Usually, we calibrate using the max probability or a specific class.
                # A better approach for multi-class calibration with OOF: 
                # We can use the OOF probabilities to fit a simple linear correction or just store the OOF stats.
                
                # Let's stick to a simpler, robust rule: **Class Weight Adjustment based on OOF Recall**.
                # If a class has low recall in OOF, we boost its probability.
                
                pass # We will compute stats instead
                
            # Calculate OOF recall per class
            oof_labels = np.argmax(oof_probs, axis=1)
            oof_recalls = []
            for i in range(n_classes):
                mask = (y == self.classes_[i])
                if np.sum(mask) > 0:
                    recall_i = np.sum(oof_labels[mask] == self.classes_[i]) / np.sum(mask)
                else:
                    recall_i = 1.0
                oof_recalls.append(recall_i)
            
            # Normalize recalls to get weights. Lower recall -> Higher weight.
            # We use inverse recall as a weight, normalized.
            inv_recalls = [1.0 / (r + 1e-6) for r in oof_recalls]
            sum_inv = sum(inv_recalls)
            self.class_weights_ = np.array([w / sum_inv for w in inv_recalls])
            
        except Exception as e:
            # Fallback to uniform weights if CV fails
            self.class_weights_ = np.ones(len(np.unique(y))) / len(np.unique(y))

        # Now fit the actual estimator on ALL data
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X, y)
        self.classes_ = self.estimator_.classes_
        return self

    def predict_proba(self, X):
        # Get raw probabilities from the fitted estimator
        raw_proba = self.estimator_.predict_proba(X)
        
        # Apply the tuned rule: multiply by class weights derived from OOF performance
        # This effectively shifts the decision boundary towards classes that were under-predicted.
        adjusted_proba = raw_proba * self.class_weights_
        
        # Renormalize to sum to 1
        adjusted_proba = adjusted_proba / adjusted_proba.sum(axis=1, keepdims=True)
        
        return adjusted_proba

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

# Re-define the pipeline structure to ensure it is available
# Note: categorical_cols and numerical_cols are assumed to be defined in the previous scope
# If they are not, we need to handle that. Based on the provided code, they are defined.

if categorical_cols:
    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols),
            ('num', 'passthrough', numerical_cols)
        ],
        remainder='drop'
    )
    base_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(n_estimators=200, max_depth=None, min_samples_split=5, min_samples_leaf=2, n_jobs=-1, random_state=42, class_weight='balanced'))
    ])
else:
    base_pipeline = RandomForestClassifier(n_estimators=200, max_depth=None, min_samples_split=5, min_samples_leaf=2, n_jobs=-1, random_state=42, class_weight='balanced')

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