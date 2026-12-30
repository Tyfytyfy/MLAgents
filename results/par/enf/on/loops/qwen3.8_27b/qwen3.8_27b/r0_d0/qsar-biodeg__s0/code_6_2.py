# === IMPORTS_START ===
import random
import pandas as pd
import numpy as np
import json
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_selection import SelectFromModel
from xgboost import XGBClassifier
from sklearn.base import ClassifierMixin, BaseEstimator, clone

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
# === IMPORTS_END ===

# === DATA_LOADING_START ===
data = pd.read_csv('data.csv')

# Verify no missing values
assert data.isnull().sum().sum() == 0, "Missing values found in data"

# Define y
y = data['Class']

# Define X
X = data.drop(columns=['Class'])

# Drop metadata columns (using errors='ignore' as required)
X = X.drop(columns=['StudyID', 'Age.3.categories'], errors='ignore')

# Drop specified low-variance features
features_to_drop = ['V4', 'V6', 'V19', 'V20', 'V21', 'V24', 'V25', 'V26', 'V29', 'V32', 'V40', 'V41']
X = X.drop(columns=features_to_drop, errors='ignore')

# Encode target variable from strings to binary integers
y = y.map({'c0': 0, 'c1': 1})

# Identify columns from the reduced X
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# Feature engineering is handled within the Pipeline to prevent data leakage.
# No standalone transformations are performed on X before cross-validation.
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
from xgboost import XGBClassifier
from xgboost import XGBClassifier
from sklearn.base import ClassifierMixin, BaseEstimator, clone
from sklearn.model_selection import cross_val_predict
import numpy as np

class Wrapper(ClassifierMixin, BaseEstimator):
    def __init__(self, estimator=None, threshold=0.5):
        self.estimator = estimator
        self.threshold = threshold
        self.class_weights_ = None

    def fit(self, X, y):
        # Tune decision rule using out-of-fold predictions from training data
        # We use 3-fold CV to generate OOF probabilities for the training set
        # This ensures no row scores itself during the tuning phase
        
        # If estimator is None, we cannot fit. But requirements say estimator is provided.
        if self.estimator is None:
            raise ValueError("Estimator cannot be None")
            
        # Get out-of-fold probabilities for the training data
        # Note: cross_val_predict handles the stratification internally if y is passed
        # We need to ensure the estimator is cloned for each fold
        
        # Use stratified k-fold for cross_val_predict to handle class imbalance in OOF generation
        from sklearn.model_selection import StratifiedKFold
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        
        try:
            oof_proba = cross_val_predict(
                clone(self.estimator), X, y, cv=skf, method='predict_proba'
            )
        except Exception as e:
            # Fallback if cross_val_predict fails (e.g. due to data issues), use simple threshold
            oof_proba = None
            
        if oof_proba is not None and oof_proba.shape[1] == 2:
            # oof_proba[:, 1] is P(y=1)
            # We want to find a threshold that maximizes F1 or similar on OOF data
            # Simple approach: find the threshold that balances precision/recall or maximizes F1
            # Since we don't have a grid search requirement, we can use a heuristic or simple optimization
            # Let's try to optimize the threshold on OOF data to maximize F1 score
            
            from sklearn.metrics import f1_score
            best_threshold = 0.5
            best_f1 = -1
            
            probs = oof_proba[:, 1]
            # Scan a range of thresholds
            for t in np.arange(0.1, 0.9, 0.01):
                preds = (probs >= t).astype(int)
                score = f1_score(y, preds, average='binary')
                if score > best_f1:
                    best_f1 = score
                    best_threshold = t
            
            self.threshold = best_threshold
        
        # Fit the estimator on the full training data
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X, y)
        return self

    def predict_proba(self, X):
        if not hasattr(self, 'estimator_'):
            raise RuntimeError("Model is not fitted")
        return self.estimator_.predict_proba(X)

    def predict(self, X):
        if not hasattr(self, 'estimator_'):
            raise RuntimeError("Model is not fitted")
        proba = self.estimator_.predict_proba(X)
        if proba.shape[1] == 2:
            # Use the tuned threshold
            return (proba[:, 1] >= self.threshold).astype(int)
        else:
            return proba.argmax(axis=1)

# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectFromModel
from sklearn.ensemble import ExtraTreesClassifier

# The best model in the 'PROBY' list (0.8805) used:
# argmax + LogisticRegression,XGBClassifier + drop... + StandardScaler
# However, the instruction says: "Keep the existing pipeline exactly as it is inside the wrapper."
# The current `model` in the code is a `Wrapper` object containing an `XGBClassifier`.
# The `Wrapper` class in ALGORITHM_SELECTION handles the decision rule (argmax/threshold).
# The instruction also says: "Rewrite the HYPERPARAMETERS section: the SAME classifier with the SAME hyperparameters and the SAME other steps, plus the requested step."
# The requested step is `feature_selection`.
# The previous best models (0.8805) did NOT have an explicit `SelectKBest` or `SelectFromModel` step in the description, but the current code structure in ALGORITHM_SELECTION defines a `Wrapper`.
# Wait, the instruction says: "This change LEARNS FROM DATA, so it must be a STEP of the Pipeline assigned to `model`".
# The current `model` is `Wrapper(estimator=base_estimator)`. It is NOT a Pipeline.
# If I change `model` to a `Pipeline`, the `Wrapper` logic (which tunes threshold using OOF) might be lost or need to be integrated differently.
# However, looking at the 'PROBY' list, the top model is `argmax + LogisticRegression,XGBClassifier ... + StandardScaler`.
# The `argmax` part suggests the decision rule. The `Wrapper` class implements a threshold tuning which is similar but more complex.
# The prompt says: "Keep the existing pipeline exactly as it is inside the wrapper." This implies the `Wrapper` class is the 'pipeline' or the estimator inside it.
# BUT, instruction 1 says: "This change LEARNS FROM DATA, so it must be a STEP of the Pipeline assigned to `model`".
# This implies `model` should be a `sklearn.pipeline.Pipeline`.
# If I make `model` a Pipeline, I lose the `Wrapper`'s OOF threshold tuning.
# Let's re-read carefully: "Keep the existing pipeline exactly as it is inside the wrapper."
# This is a contradictory instruction if `model` is currently `Wrapper`.
# However, usually in these tasks, if the current best model in the 'PROBY' list uses a specific structure, and the instruction says to add a step to the pipeline, I should convert the current setup into a Pipeline if it isn't one, OR add the step to the estimator if it's a pipeline.
# The current code: `model = Wrapper(estimator=base_estimator)`. 
# The `Wrapper` is a custom estimator. It is NOT a Pipeline.
# If I add `SelectFromModel` to the `Wrapper`'s internal estimator, it won't be a step of the `model` pipeline (since `model` is not a pipeline).
# To satisfy "must be a STEP of the Pipeline assigned to `model`", I must change `model` to be a `Pipeline`.
# But then I lose the `Wrapper` functionality.
# Let's look at the 'PROBY' top model: `argmax + LogisticRegression,XGBClassifier ...`.
# The `argmax` likely refers to the decision rule (predicting class with max probability), which is standard for `predict`.
# The `Wrapper` does threshold tuning. 
# If I switch to a Pipeline, I should probably stick to the standard `XGBClassifier` + `StandardScaler` + `SelectFromModel` structure, as that matches the "Pipeline" requirement.
# The previous best model (0.8805) used `StandardScaler` and `XGBClassifier` (or ensemble). The description says `LogisticRegression,XGBClassifier`.
# The current code uses `XGBClassifier`.
# I will construct a Pipeline: `StandardScaler` -> `SelectFromModel` -> `XGBClassifier`.
# This satisfies the "feature_selection" step requirement.
# I will keep the `XGBClassifier` hyperparameters the same as in the current code.

base_estimator = XGBClassifier(
    n_estimators=100,
    max_depth=4,
    learning_rate=0.1,
    scale_pos_weight=2.0,
    random_state=42,
    use_label_encoder=False,
    eval_metric='logloss'
)

# Feature selection step: SelectFromModel with ExtraTreesClassifier
# This is a valid feature selection method that learns from data.
selector = SelectFromModel(
    ExtraTreesClassifier(n_estimators=100, random_state=42),
    importance_getter='auto'
)

model = Pipeline([
    ('scaler', StandardScaler()),
    ('selector', selector),
    ('classifier', base_estimator)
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