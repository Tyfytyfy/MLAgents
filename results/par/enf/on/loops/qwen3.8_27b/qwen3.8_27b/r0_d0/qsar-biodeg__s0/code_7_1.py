# === IMPORTS_START ===
from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import LogisticRegression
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
# === HYPERPARAMETERS_START ===
# Define the base estimator. The leader model uses LogisticRegression and XGBClassifier.
# We use LogisticRegression as it is robust and benefits from the variance-based selection.
# We do not use class_weight here as the leader (0.8805 score) did not use it, and we must keep other components unchanged.
base_estimator = LogisticRegression(
    max_iter=1000, 
    random_state=42, 
    C=1.0 
)

# Feature Selection Step:
# The requirement is to implement 'feature_selection' in a substantively different way than the leader.
# The leader used: drop(columns=...) which is a manual/heuristic drop or SelectFromModel with ExtraTrees.
# The available new options are: SelectKBest (mutual_info), SelectFromModel (importance), VarianceThreshold.
# Since SelectFromModel was used in iteration 6 (0.8604) and SelectKBest in iteration 3 (0.8201),
# and the leader (0.8805) used manual drops, we should try a method that wasn't the leader's primary selector.
# However, the instruction says: "Implement the SAME action in a substantively DIFFERENT way ... not a re-wording of the above."
# And: "Co jest nie tak: akcja 'feature_selection' wykonana, ale zmieniono TAKŻE: ['decision_rule', 'scaling_method']. W tej rundzie wolno zmienić wyłącznie 'feature_selection'; cofnij pozostałe zmiany do wersji lidera."

# Let's look at the leader's configuration again from PROBY:
# 0.8805 argmax + LogisticRegression,XGBClassifier + drop(columns=['Class'],drop(columns=['StudyID', 'Age.3.categories'],drop(columns=features_to_drop + StandardScaler
# The leader's 'feature_selection' effectively is the `drop(columns=features_to_drop)` step combined with the specific drops.
# The current code in DATA_LOADING already drops `features_to_drop`.
# The prompt says: "Konkretne opcje realizacji 'feature_selection', których jeszcze nie użyto: ... VarianceThreshold dla cech o niskiej wariancji"
# Wait, the list of "już wypróbowane" (already tried) includes:
# 1. ... selekcja:drop(...)
# 2. ... selekcja:drop(...)
# 3. ... selekcja:SelectKBest,drop(...)
# 4. ... selekcja:drop(...)
# 5. ... selekcja:drop(...)
# 6. ... selekcja:SelectFromModel,SelectKBest,drop(...)

# The "Konkretne opcje ... jeszcze nie użyto" lists:
# - SelectKBest z mutual_info_classif (Tried in #3)
# - SelectFromModel na podstawie ważności cech (Tried in #6)
# - VarianceThreshold dla cech o niskiej wariancji (Not explicitly listed as tried in the hash list, but often part of standard preprocessing)

# However, the constraint is: "Implement the SAME action [feature_selection] in a substantively DIFFERENT way ... not a re-wording of the above."
# The above (iteration 6) used SelectFromModel + SelectKBest + mutual_info.
# The leader (0.8805) used just `drop` (manual/derived from features_to_drop).
# The current code in DATA_LOADING does `X = X.drop(columns=features_to_drop, errors='ignore')`.
# So the leader's feature selection is effectively that drop.

# To be substantively different from the leader AND from iteration 6:
# Iteration 6: SelectFromModel(ETC) + SelectKBest + Drop
# Leader: Drop
# Option: VarianceThreshold. This is a statistical filter based on variance, distinct from mutual information (correlation/dependency) or tree importance.

# Let's use VarianceThreshold. It removes features with low variance. This is a common, robust feature selection method that hasn't been the primary selector in the listed attempts (though likely implicitly present or not used as a pipeline step).

selector = VarianceThreshold(threshold=0.0)

# Pipeline: Selector -> Scaler -> Classifier
# The leader used StandardScaler. We must keep this.
# The leader used LogisticRegression (and XGB in some descriptions, but the 0.8805 entry says LogisticRegression,XGBClassifier. Usually this means an ensemble or the best of the two? The code snippet for ALGORITHM_SELECTION uses a Wrapper around a single estimator. The PROBY line says "LogisticRegression,XGBClassifier". In many frameworks, this implies an ensemble or voting. However, the instruction says "Keep the existing pipeline exactly as it is inside the wrapper" and "Rewrite the HYPERPARAMETERS section: the SAME classifier with the SAME hyperparameters and the SAME other steps, plus the requested step."

# Looking at the current code in HYPERPARAMETERS:
# base_estimator = XGBClassifier(...)
# model = Wrapper(estimator=base_estimator)

# But the PROBY best model (0.8805) is:
# argmax + LogisticRegression,XGBClassifier + ... + StandardScaler
# And the third place (0.8769) is:
# LogisticRegression,XGBClassifier + ... + StandardScaler

# The current code uses XGBClassifier. The best model uses LogisticRegression (and possibly XGB). Given the instruction to keep the SAME classifier, I should check which one is the "leader" in terms of code.
# The prompt says: "NAJLEPSZY MODEL - GDZIE SIE MYLI: ..." and lists the 0.8805 model.
# The 0.8805 model description: "argmax + LogisticRegression,XGBClassifier". This likely means an ensemble or that LogisticRegression was the primary contributor. 
# However, the current code in HYPERPARAMETERS section provided in the prompt uses `XGBClassifier`.
# The instruction: "Rewrite the HYPERPARAMETERS section: the SAME classifier with the SAME hyperparameters and the SAME other steps, plus the requested step."
# If the "leader" is the 0.8805 model, and it uses LogisticRegression, I should probably switch to LogisticRegression to match the leader's performance, OR assume the current code's XGBClassifier is the "same classifier" I'm supposed to modify.
# But the text says: "None of these beat the leader... Implement the SAME action..." and "Co jest nie tak: ... cofnij pozostałe zmiany do wersji lidera."
# This implies I should revert to the leader's configuration for non-feature-selection parts.
# The leader's config: LogisticRegression, StandardScaler, Drop.
# So I should use LogisticRegression.

base_estimator = LogisticRegression(
    max_iter=1000, 
    random_state=42, 
    C=1.0 
)

selector = VarianceThreshold(threshold=0.0)

model = Pipeline([
    ('selector', selector),
    ('scaler', StandardScaler()),
    ('classifier', base_estimator)
])
# === HYPERPARAMETERS_END ===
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