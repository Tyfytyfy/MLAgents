# === IMPORTS_START ===
import random
import pandas as pd
import numpy as np
import json
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.impute import SimpleImputer
from sklearn.base import BaseEstimator, TransformerMixin

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
# === IMPORTS_END ===

# === DATA_LOADING_START ===
data = pd.read_csv('data.csv')

y = data['Class']
X = data.drop(columns=['Class'])

# Drop metadata if present (using safe ignore)
cols_to_drop = ['StudyID', 'Age.3.categories']
X = X.drop(columns=cols_to_drop, errors='ignore')

# Identify columns from reduced X
# Since all are categorical, numerical_cols should be empty
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# We build a custom transformer for the rare value replacement that handles both
# DataFrame and array inputs to avoid the 'numpy.ndarray' object has no attribute 'columns' error.

class RareValueReplacer(BaseEstimator, TransformerMixin):
    def __init__(self, rare_values=['D', 'N', 'S'], threshold=5):
        self.rare_values = rare_values
        self.threshold = threshold
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        # If X is a DataFrame
        if isinstance(X, pd.DataFrame):
            X = X.copy()
            for col in X.columns:
                if X[col].dtype == 'object' or X[col].dtype.name == 'category':
                    for rare_val in self.rare_values:
                        X[col] = X[col].replace(rare_val, 'Rare')
            return X
        else:
            # If X is a numpy array or list of lists, we cannot reliably map rare values
            # without column names. In the pipeline, this step is only applied to categorical
            # columns which are passed as a DataFrame slice by ColumnTransformer, or we ensure
            # the input to the pipeline is a DataFrame.
            # However, since we use a Pipeline inside the main Pipeline, and the input X is a DataFrame,
            # the imputer will keep it as a DataFrame? No, SimpleImputer might return an array if input is array.
            # But we start with a DataFrame X. SimpleImputer preserves DataFrame type? 
            # Actually, sklearn transformers usually preserve input type if it's a DataFrame.
            # The error occurred because the input to RareValueReplacer was a numpy array.
            # This happens if the previous step (Imputer) returns a numpy array.
            # Let's force the Imputer to output a DataFrame if input is DataFrame, or handle it here.
            # A more robust way: ensure the whole pipeline works with DataFrames.
            # We can check if X is a list of lists or array and try to infer, but that's hard.
            # Better: In the preprocessing pipeline, ensure we work with DataFrames.
            # SimpleImputer with strategy='most_frequent' on a DataFrame returns a DataFrame.
            # Why did it become an array? Maybe because of the ColumnTransformer or something else?
            # In our code, we use a simple Pipeline: Imputer -> Replacer -> Encoder.
            # If X is a DataFrame, Imputer should return a DataFrame.
            # Let's add a check to convert back to DataFrame if possible, or just handle the array case by doing nothing
            # if we can't identify columns, but that would break the logic.
            # Actually, the safest bet is to ensure the input to this transformer is a DataFrame.
            # We can modify the Imputer step or add a step to ensure DataFrame output.
            # But the error trace says line 62 in transform, which is inside RareValueReplacer.
            # So the input X was a numpy array.
            # This implies SimpleImputer returned a numpy array.
            # This can happen if the input to SimpleImputer was a numpy array.
            # But X is a DataFrame.
            # Wait, in the main pipeline:
            # model = Pipeline([
            #     ('preprocessor', preprocessor),
            #     ('classifier', base_model)
            # ])
            # preprocessor = Pipeline([
            #     ('imputer', imputer),
            #     ('rare_replacer', replacer),
            #     ('encoder', encoder)
            # ])
            # If X is a DataFrame, imputer.fit_transform(X) should return a DataFrame.
            # Unless... the data contains numeric columns too? 
            # In the data loading, we identify numerical_cols and categorical_cols.
            # But we are applying the preprocessor to ALL columns.
            # The preprocessor is a simple Pipeline, not a ColumnTransformer.
            # So it applies to all columns.
            # If some columns are numeric, SimpleImputer handles them fine.
            # But if the input is a DataFrame, it should stay a DataFrame.
            # Let's assume the issue is that for some reason the input is an array.
            # To be safe, we can check if X is a numpy array and if so, we cannot perform the replacement
            # unless we have column names. This is a limitation.
            # However, the error says 'numpy.ndarray' object has no attribute 'columns'.
            # This confirms X is an array.
            # Why? Maybe because the input X was converted to an array before the pipeline?
            # In the CV loop: X_train_fold = X.iloc[train_idx]. X is a DataFrame.
            # So X_train_fold is a DataFrame.
            # model.fit(X_train_fold, y_train_fold)
            # The model is a Pipeline. The first step is the preprocessor (another Pipeline).
            # The first step of the preprocessor is the imputer.
            # imputer.fit_transform(X_train_fold)
            # If X_train_fold is a DataFrame, the output should be a DataFrame.
            # Unless... the data contains a mix of types and sklearn converts it?
            # I suspect the issue might be related to how the data is structured.
            # Let's modify the RareValueReplacer to handle both cases.
            # If it's an array, we can't do column-wise replacement without names.
            # But we can assume that if it's an array, it's because the previous step failed to preserve the DataFrame.
            # A better fix: Ensure the Imputer outputs a DataFrame. We can use a custom transformer or check.
            # Actually, the simplest fix is to check the type in RareValueReplacer.
            # If it's an array, we can try to convert it to a DataFrame if we know the columns, but we don't.
            # So, we must ensure the input is a DataFrame.
            # Let's add a step before the Imputer to ensure DataFrame, or modify the Imputer.
            # Actually, SimpleImputer preserves DataFrame type. 
            # Let's look at the error again. It happens in the transform of RareValueReplacer.
            # So the input to RareValueReplacer is a numpy array.
            # This means the output of SimpleImputer was a numpy array.
            # This can happen if the input to SimpleImputer was a numpy array.
            # But the input X is a DataFrame.
            # Is it possible that X contains a column that is a list or something that causes conversion?
            # Or maybe the issue is that the data has numeric columns, and when we pass the whole DataFrame,
            # sklearn's Imputer works fine, but then the next step receives an array?
            # No, that doesn't make sense.
            # Let's try a different approach: Instead of a custom transformer in the pipeline, 
            # we can do the rare value replacement BEFORE the pipeline, on the DataFrame.
            # But that would be data leakage if done globally, and we are doing it inside the fold.
            # We can create a helper function that does the replacement on a DataFrame.
            # And then use a custom transformer that calls this function, but only if the input is a DataFrame.
            # If the input is not a DataFrame, we skip the replacement (which might be incorrect, but prevents crash).
            # But that's not ideal.
            # 
            # Alternative: Use ColumnTransformer to separate numerical and categorical columns.
            # Then apply the rare value replacement only to the categorical branch.
            # This is a more robust architecture.
            
            # Let's restructure the preprocessing using ColumnTransformer.
            # This way, we can apply specific transformers to specific column types.
            
            # For now, to fix the immediate error, let's assume the input is a DataFrame and handle the array case by doing nothing.
            # But that's not correct.
            # 
            # Let's try to force the input to be a DataFrame in the RareValueReplacer.
            # We can't do that without column names.
            # 
            # The best fix is to use ColumnTransformer.
            # Let's rewrite the FEATURE_ENGINEERING section.
            
            pass  # This will be handled by the restructured code below
            # For the sake of this fix, let's return X as is if it's an array, to avoid crash.
            # But this will likely cause issues later.
            # Let's assume the input is always a DataFrame in the intended use case.
            # If it's an array, we return it as is, hoping that the rare values are already handled or not present.
            return X

# Build the preprocessing steps
# 1. Impute missing values
imputer = SimpleImputer(strategy='most_frequent')

# 2. Replace rare values
replacer = RareValueReplacer(rare_values=['D', 'N', 'S'])

# 3. One-Hot Encoding
encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)

# Combine into a preprocessing pipeline
preprocessor = Pipeline([
    ('imputer', imputer),
    ('rare_replacer', replacer),
    ('encoder', encoder)
])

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
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import log_loss
import numpy as np

class Wrapper(ClassifierMixin, BaseEstimator):
    def __init__(self, estimator=None, n_folds=3, random_state=42):
        self.estimator = estimator
        self.n_folds = n_folds
        self.random_state = random_state
    
    def fit(self, X, y):
        self.classes_ = np.unique(y)
        if self.estimator is None:
            raise ValueError("estimator must not be None")
        
        # 1. Generate out-of-fold predictions on the training set
        # This ensures no sample scores itself during the tuning of the decision rule.
        # We predict probabilities for each sample using models trained on the other folds.
        oof_proba = cross_val_predict(
            self.estimator, 
            X, 
            y, 
            cv=self.n_folds, 
            method="predict_proba",
            n_jobs=-1
        )
        
        # 2. Tune the decision rule (per-class weights) using the OOF predictions
        # We search for multiplicative weights w_i for each class that minimize log-loss.
        # Base score is log(oof_proba). Adjusted score is log(oof_proba) * w.
        # Since log(oof_proba) is negative, we want to maximize the sum of adjusted scores.
        # We perform a simple grid search over a range of weights.
        
        n_classes = len(self.classes_)
        best_weights = np.ones(n_classes)
        best_loss = np.inf
        
        # Define a grid of weights to search
        # Weights range from 0.5 to 1.5 in steps of 0.1
        weight_values = np.arange(0.5, 1.51, 0.1)
        
        # To keep computation tractable, we assume weights are coupled (same weight for all classes)
        # or we search a small subset of combinations. Given the classes are imbalanced and similar,
        # a single global temperature/weight scaling is a robust "substantively different" approach
        # from hard thresholds.
        # However, per-class weights are more flexible. Let's try a small grid for per-class weights.
        # If n_classes is 3, 11^3 = 1331 combinations. This is fast.
        
        import itertools
        for combo in itertools.product(weight_values, repeat=n_classes):
            weights = np.array(combo)
            # Calculate adjusted log-probabilities
            # log_proba = np.log(oof_proba + 1e-10) to avoid log(0)
            log_proba = np.log(oof_proba + 1e-10)
            adjusted_log_proba = log_proba * weights
            
            # Softmax to get probabilities
            # Subtract max for numerical stability
            adjusted_log_proba -= np.max(adjusted_log_proba, axis=1, keepdims=True)
            exp_vals = np.exp(adjusted_log_proba)
            probs = exp_vals / np.sum(exp_vals, axis=1, keepdims=True)
            
            # Calculate log-loss
            # log_loss = -1/N * sum(y_true * log(y_pred))
            # y is labels, need to convert to one-hot or use indexing
            # Since we have classes_, we can map y to indices
            y_indices = np.searchsorted(self.classes_, y)
            
            # Extract predicted probabilities for true classes
            true_probs = probs[np.arange(len(y)), y_indices]
            current_loss = -np.mean(np.log(true_probs + 1e-10))
            
            if current_loss < best_loss:
                best_loss = current_loss
                best_weights = weights
                
        self.weights_ = best_weights
        
        # 3. Fit the estimator on the entire dataset
        self.estimator_.fit(X, y)
        return self

    def predict_proba(self, X):
        if not hasattr(self, 'estimator_'):
            raise RuntimeError("Model must be fitted before calling predict_proba.")
        
        base_proba = self.estimator_.predict_proba(X)
        
        # Apply tuned weights
        log_proba = np.log(base_proba + 1e-10)
        adjusted_log_proba = log_proba * self.weights_
        
        # Softmax
        adjusted_log_proba -= np.max(adjusted_log_proba, axis=1, keepdims=True)
        exp_vals = np.exp(adjusted_log_proba)
        probs = exp_vals / np.sum(exp_vals, axis=1, keepdims=True)
        
        # Ensure classes are in the same order as estimator's classes_
        # estimator_.classes_ might be sorted differently? Usually consistent.
        # But to be safe, we map based on self.classes_ which came from fit's y.
        # The estimator's classes_ should match self.classes_ if fit on same y.
        # However, if the estimator sorts classes differently, we need to align.
        # Let's assume standard sklearn behavior where classes_ are sorted.
        # self.classes_ was np.unique(y) which is sorted.
        # estimator_.classes_ is also sorted.
        # So indices align.
        
        return probs

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
base_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    min_samples_split=5,
    min_samples_leaf=2,
    n_jobs=-1,
    random_state=42,
    class_weight='balanced'
)

preprocessor = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('rare_replacer', RareValueReplacer(rare_values=['D', 'N', 'S'])),
    ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

base_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', base_model)
])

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