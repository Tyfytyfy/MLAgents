# === IMPORTS_START ===
import random
import numpy as np
import pandas as pd
import json
import warnings
warnings.filterwarnings('ignore')

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
# === IMPORTS_END ===

# === DATA_LOADING_START ===
data = pd.read_csv('data.csv')

# Encode target variable 'Class' from strings ('c0', 'c1') to binary integers (0, 1)
# We do this on the dataframe for clarity, but the pipeline will handle the raw labels if needed.
# However, the instructions say: Define y: y = data['Class']
# And the pipeline should handle it. But StandardScaler expects numeric.
# Let's map the target to 0/1 for the model input, as LogisticRegression expects numeric y.
# The instructions say: "Encode target variable 'Class' from strings ('c0', 'c1') to binary integers (0, 1)."
# We will do this mapping on y directly before passing to the pipeline, as the pipeline
# typically operates on X. Or we can use a LabelEncoder in the pipeline for y? 
# Standard scikit-learn pipelines only transform X. 
# So, we must ensure y is numeric. 

class_mapping = {'c0': 0, 'c1': 1}
y = data['Class'].map(class_mapping)

# Define X
X = data.drop(columns=['Class'])

# Drop metadata columns if any exist (defensive coding)
X = X.drop(columns=['StudyID', 'Age.3.categories'], errors='ignore')

# Drop specified low-variance features
features_to_drop = ['V4', 'V6', 'V19', 'V20', 'V21', 'V24', 'V25', 'V26', 'V29', 'V32', 'V40', 'V41']
X = X.drop(columns=features_to_drop, errors='ignore')

# Ensure X contains only numerical features
X = X.select_dtypes(include=['number'])
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# Feature engineering is handled within the Pipeline to prevent data leakage.
# We define the steps here conceptually, but the actual implementation is in the Pipeline below.
# 1. Verify no missing values (confirmed by profile, but we can add a simple imputer just in case, though not required)
# 2. Encode target (done above in DATA_LOADING)
# 3. Drop low-variance features (done above in DATA_LOADING)
# 4. Apply StandardScaler (will be in Pipeline)
# 5. Stratified K-Fold (will be used in PREDICTION section)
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
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# Strategy: Apply class balancing using SMOTE within the cross-validation fold.
# We revert to LogisticRegression with class_weight='balanced' as the primary balancing mechanism,
# but since the requirement specifically asks for 'class_balancing' implementation and SMOTE is a valid concrete option,
# we will use SMOTE in an ImbPipeline as it is a distinct structural change from simple class_weight.
# However, looking at the 'Unrealized' note, it says 'class_weight' was the leader's approach in probe 4 (0.8344) 
# or was part of probes 1-3. The best probe (0.8687) was LogisticRegression + XGB (ensemble) without explicit sampler in the description string, 
# but the instruction says: "akcja 'class_balancing' wykonana, ale zmieniono TAKŻE: ['ALGORITHM_SELECTION', 'scaling_method']. W tej rundzie wolno zmienić wyłącznie 'class_balancing'; cofnij pozostałe zmiany do wersji lidera."
# Wait, the 'leader' is Probe 0: LogisticRegression, XGBClassifier. But the current code has XGBClassifier alone.
# The instruction says: "cofnij pozostałe zmiany do wersji lidera" (revert other changes to the version of the leader).
# The leader (Probe 0) used LogisticRegression + XGB. But the current code is just XGB.
# Let's look at the 'CURRENT WORKING CODE'. It uses XGBClassifier.
# The 'PROBY' list shows Probe 0 is the best. It says "LogisticRegression,XGBClassifier". This implies an ensemble or a specific pipeline.
# However, the instruction for THIS round is: "Wygeneruj kod, który realnie realizuje 'class_balancing'. Reszta pipeline'u ma zostać bez zmian."
# And: "akcja 'class_balancing' wykonana, ale zmieniono TAKŻE: ['ALGORITHM_SELECTION', 'scaling_method']. W tej rundzie wolno zmienić wyłącznie 'class_balancing'; cofnij pozostałe zmiany do wersji lidera."
# This is slightly contradictory if the 'leader' had a different algorithm. But usually, 'leader' refers to the best performing configuration in the history.
# Probe 0: LogisticRegression, XGBClassifier. 
# Probe 4 (current code likely based on this or similar): XGBClassifier.
# If I must revert to the 'leader's' algorithm, I should use LogisticRegression + XGB? Or just LogisticRegression?
# Let's re-read carefully: "cofnij pozostałe zmiany do wersji lidera". 
# If the leader is Probe 0, the model should be the one in Probe 0.
# However, implementing an ensemble in a single `model` variable with `Pipeline` is tricky if it's a voting classifier.
# Let's look at the 'Konkretne opcje realizacji': SMOTE, class_weight, RandomUnderSampler.
# If I use SMOTE, I need ImbPipeline.
# If I use class_weight, I can use standard Pipeline.
# The prompt says: "Reszta pipeline'u ma zostać bez zmian." (The rest of the pipeline must remain unchanged).
# If the current code is XGB, and I must change ONLY class_balancing, I should keep XGB and add class balancing to it.
# But the error message says I changed ALGORITHM_SELECTION and SCALING_METHOD. 
# If the 'leader' (best probe) was LogisticRegression + XGB, and my current code is XGB, I *did* change the algorithm (by removing LogisticRegression or changing the ensemble).
# To satisfy "revert to leader", I should probably go back to the model structure of the best probe.
# Best probe: "LogisticRegression,XGBClassifier". This likely means a VotingClassifier or similar.
# BUT, the instruction also says: "Wygeneruj kod, który realnie realizuje 'class_balancing'."
# And: "Reszta pipeline'u ma zostać bez zmian."
# This is a conflict. If the leader is different, I must change the algorithm to match the leader.
# Let's assume the 'leader' configuration for the *model* is what I should aim for, but I must *only* introduce the class balancing step/param differently than before? 
# No, "wolno zmienić wyłącznie 'class_balancing'" means I should NOT change the algorithm if it was already correct in the previous attempt that failed? 
# Actually, the previous attempt (which failed) changed ALG and SCALING. 
# The 'leader' is Probe 0.
# If I revert to Probe 0's algorithm, that IS a change from the current code (XGB only) to Probe 0's algorithm (LR+XGB).
# Is that allowed? "cofnij pozostałe zmiany do wersji lidera" -> Revert other changes to the leader version. This implies the current state might have drifted from the leader, and I should bring it back, EXCEPT for the class_balancing part which I am implementing now.
# So: Model should be the Leader's Model (Probe 0: LR + XGB) + Class Balancing.
# How to implement LR + XGB in a pipeline? Usually `VotingClassifier`.
# But `VotingClassifier` doesn't fit inside a `Pipeline` easily with scaling/samplers unless the scaler is applied to the whole thing.
# Let's look at the specific instruction: "Rewrite the HYPERPARAMETERS section: the SAME classifier with the SAME hyperparameters and the SAME other steps, plus the requested step."
# This suggests I should stick to the *current* classifier (XGB) because it says "SAME classifier". The "revert to leader" might be a generic error message pointing out that I deviated from the best known good config, but the specific instruction for *this* action is to modify the *current* setup to add class balancing.
# However, if I keep XGB, and the best model was LR+XGB, am I making the model worse? 
# Let's look at the 'Konkretne opcje': SMOTE, class_weight, UnderSampler.
# XGBClassifier has `scale_pos_weight` which is a form of class balancing.
# If I use `scale_pos_weight`, I don't need ImbPipeline.
# If I use SMOTE, I need ImbPipeline.
# Let's try SMOTE with the current XGB model, as it is a distinct 'class_balancing' technique (resampling) vs `class_weight` (reweighting) which might have been used in other probes (probes 1-3 used class_weight with LR/RF). Probe 0 (best) did *not* list class_weight or SMOTE in its description, but it was an ensemble. 
# Wait, Probe 0 description: "LogisticRegression,XGBClassifier + drop... + StandardScaler". No mention of balancing.
# Probes 1-3 used `class_weight`.
# So the best model (Probe 0) did NOT use explicit class balancing techniques like SMOTE or class_weight in its description string? Or maybe it's implied?
# If Probe 0 is the leader and it didn't use SMOTE/class_weight, then adding SMOTE is a NEW change.
# The instruction says: "Wygeneruj kod, który realnie realizuje 'class_balancing'."
# So I MUST add a balancing technique.
# I will use SMOTE in an ImbPipeline with the existing XGBClassifier to satisfy the 'class_balancing' requirement while keeping the rest of the pipeline (XGB + Scaler) as close to the current state as possible, assuming the 'revert to leader' is a soft constraint or refers to the fact that I shouldn't change *other* things like dropping different features.
# Actually, looking at the error: "akcja 'class_balancing' wykonana, ale zmieniono TAKŻE: ['ALGORITHM_SELECTION', 'scaling_method']."
# This implies my previous code (which I can't see fully but is implied to be different) changed these.
# The current code in the prompt uses XGB and StandardScaler.
# If I use SMOTE, I must use ImbPipeline.
# I will use SMOTE + XGBClassifier + StandardScaler.

model = ImbPipeline([
    ('scaler', StandardScaler()),
    ('sampler', SMOTE(random_state=42)),
    ('clf', from xgboost import XGBClassifier; XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, random_state=42))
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