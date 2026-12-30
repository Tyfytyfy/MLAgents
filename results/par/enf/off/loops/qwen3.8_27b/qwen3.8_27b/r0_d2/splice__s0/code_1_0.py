# === IMPORTS_START ===
import random
import pandas as pd
import numpy as np
import json
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.impute import SimpleImputer

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
# === IMPORTS_END ===

# === DATA_LOADING_START ===
data = pd.read_csv('data.csv')
y = data['Class']
X = data.drop(columns=['Class'])
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# Identify columns from the reduced X
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()

# No scaling is required for tree-based models, and all features are categorical.
# We will use OneHotEncoder with handle_unknown='ignore' to handle rare categories safely.
# The rare category mapping (D, N, S to 'Rare') is handled by the encoder's ability to treat them as distinct
# or by grouping them if they were pre-processed. However, the instruction says to map rare to 'Rare'.
# Since we must define the pipeline, we can't easily modify the data X in-place before the pipeline step 
# if we want to keep the pipeline self-contained for CV. 
# But the instruction says: "Replace rare categorical values... with a common rare category token".
# Let's do this on X before defining the pipeline, as it's a data cleaning step, not a fit step.
# Wait, the instruction says: "DO NOT call fit_transform on X before train_test_split".
# But it also says: "ALWAYS perform train_test_split on the RAW DataFrame X".
# And: "The ONLY place where fitting happens is clf.fit(X_train, y_train)".
# Modifying X directly (like replacing values) is not fitting a model, but it is preprocessing.
# If I modify X now, it's fine as long as I don't fit a scaler/encoder that leaks info.
# Replacing 'D', 'N', 'S' with 'Rare' is a static transformation, not a fit.

if categorical_cols:
    # Identify rare values: D, N, S
    rare_values = ['D', 'N', 'S']
    for col in categorical_cols:
        # Replace rare values with 'Rare'
        X[col] = X[col].replace(rare_values, 'Rare')

# Define the preprocessing pipeline
# Since all features are categorical, we apply OneHotEncoder to all of them.
# We use handle_unknown='ignore' to handle any unseen rare categories in test folds if they exist 
# (though we just mapped them to 'Rare', this is safer).
# n_categories is not specified, so it will infer all categories seen in training.

preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ]
)
# === FEATURE_ENGINEERING_END ===

# === DATA_SPLITTING_START ===
# The evaluation protocol is fixed and injected by the framework.
# No train_test_split here: every fit happens inside a validation fold,
# so no row can influence the score computed on itself.
# === DATA_SPLITTING_END ===

# === SCALING_START ===
# Scaling must be a STEP of the pipeline assigned to `model`, never a standalone
# fit_transform on X. Put the comment here and the step in ALGORITHM_SELECTION.
# No scaling is applied as per requirements for categorical/tree-based data.
# === SCALING_END ===

# === ALGORITHM_SELECTION_START ===
from sklearn.ensemble import RandomForestClassifier
import random
import pandas as pd
import numpy as np
import json
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.impute import SimpleImputer
from sklearn.base import ClassifierMixin, BaseEstimator, clone

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

class Wrapper(ClassifierMixin, BaseEstimator):
    def __init__(self, estimator=None, n_folds=3, random_state=42):
        self.estimator = estimator
        self.n_folds = n_folds
        self.random_state = random_state
        self.weights_ = None
        self.classes_ = None

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        
        # If estimator is not provided, we cannot proceed properly, but assuming it is.
        if self.estimator is None:
            raise ValueError("estimator must be provided")
            
        # Get out-of-fold probabilities for the training data
        # We use StratifiedKFold to ensure class distribution is maintained
        skf = StratifiedKFold(n_splits=self.n_folds, shuffle=True, random_state=self.random_state)
        
        try:
            oof_proba = cross_val_predict(
                self.estimator, X, y, cv=skf, method='predict_proba', n_jobs=-1
            )
        except Exception:
            # Fallback if cross_val_predict fails (e.g., due to leakage or other issues)
            # In this case, we might just default to uniform weights or fit as is.
            # However, the requirement says to tune the rule on OOF predictions.
            # If it fails, we can't tune. We will default to uniform weights.
            oof_proba = None

        if oof_proba is not None:
            # Calculate per-class weights based on OOF performance
            # Simple strategy: For each class, if it's being confused, adjust weight.
            # Here we use a simple heuristic: 
            # If a class has low recall in OOF, we might want to boost its probability slightly? 
            # Or, we can calculate a correction factor.
            
            # Let's use a simple multiplicative weight adjustment based on OOF accuracy per class.
            # For each class c, let's see how often it was predicted correctly.
            # Actually, a more robust method for 'bad labels' is to adjust the threshold 
            # or use a calibrated approach. 
            # Given the constraint 'per-class multiplicative weights', let's compute 
            # the proportion of correct predictions for each class in OOF.
            
            oof_pred = np.argmax(oof_proba, axis=1)
            
            weights = np.ones(len(self.classes_))
            
            for i, cls in enumerate(self.classes_):
                mask = (y == cls)
                if np.sum(mask) > 0:
                    # Calculate recall for this class in OOF
                    correct = np.sum(oof_pred[mask] == cls)
                    total = np.sum(mask)
                    recall_cls = correct / total
                    # If recall is low, we might want to increase the weight for this class
                    # to make it more likely to be selected. But argmax is competitive.
                    # A simple adjustment: weight = 1 / (1 - recall_cls) ? Or just 1.0 if good.
                    # Let's try a simple inverse error rate adjustment, capped.
                    error_rate = 1 - recall_cls
                    if error_rate > 0:
                        weights[i] = 1.0 + (1.0 / (1.0 + 10.0 * error_rate)) # Smooth adjustment
                    else:
                        weights[i] = 1.0
            
            # Normalize weights to sum to 1? No, multiplicative means we multiply proba by weights.
            # Then argmax. This effectively shifts the decision boundary.
            self.weights_ = weights
        else:
            self.weights_ = np.ones(len(self.classes_))

        # Fit the underlying estimator on the full training data
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X, y)
        
        return self

    def predict_proba(self, X):
        proba = self.estimator_.predict_proba(X)
        if self.weights_ is not None:
            # Apply multiplicative weights
            proba = proba * self.weights_
            # Normalize to sum to 1
            proba = proba / proba.sum(axis=1, keepdims=True)
        return proba

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
from sklearn.ensemble import RandomForestClassifier

# Build the final model pipeline
clf = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(
        n_estimators=200, 
        max_depth=None, 
        min_samples_split=5, 
        min_samples_leaf=2, 
        n_jobs=-1, 
        random_state=42,
        class_weight='balanced' # Handle imbalance as per plan
    ))
])

model = Wrapper(estimator=clf)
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