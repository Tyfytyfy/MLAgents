# === IMPORTS_START ===
    # === IMPORTS_START ===
import random
import pandas as pd
import numpy as np
import json
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
# === IMPORTS_END ===
# === IMPORTS_END ===

# === DATA_LOADING_START ===
# Load the dataset
data = pd.read_csv('data.csv')

# Define target and features
y = data['class']
X = data.drop(columns=['class'])

# Drop metadata columns if they exist (safety instruction)
X = X.drop(columns=['StudyID', 'Age.3.categories'], errors='ignore')

# Identify columns from the reduced X
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# Label encode target
le = LabelEncoder()
y = le.fit_transform(y)

# Ensure X is a DataFrame with original column names for the pipeline
# (No fit_transform here, as per CRITICAL PIPELINE RULE)
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# === FEATURE_ENGINEERING_START ===
# Domain Knowledge: Zernike moments describe shape via polynomial coefficients.
# Higher order moments (att36-att47) capture fine details/noise, while lower order (att1-att15) capture global shape.
# We create features that highlight the relative contribution of fine details vs global shape,
# which helps distinguish digits like 1 (simple) vs 7/4 (complex) or 6 vs 9 (similar global, different local).

# 1. Ratio of high-order to low-order energy: Captures 'complexity' or 'detail level'.
#    Digits like 8 or 0 have high symmetry (low high-order noise relative to main body?), 
#    while jagged digits like 1 or 7 might have different profiles.
#    Using att36 (high) / att3 (low) as a proxy for detail/simplicity ratio.
X['detail_to_global_ratio'] = X['att36'] / (X['att3'] + 1e-8)

# 2. Difference between adjacent major moments: Captures specific shape deviations.
#    att10 and att11 are significant mid-order moments. Their difference indicates asymmetry in specific directions.
#    This helps distinguish digits with similar overall size but different internal structures (e.g., 6 vs 9).
X['mid_order_asymmetry'] = X['att11'] - X['att10']

# 3. Interaction of first few moments: Captures the 'core' shape signature.
#    Multiplying att2 and att3 creates a feature sensitive to the joint distribution of the first two significant Zernike terms.
#    This often correlates with the basic orientation and width of the digit.
X['core_shape_interaction'] = X['att2'] * X['att3']

# 4. Ratio of late-stage moments: Captures higher-frequency noise/detail.
#    att45 and att46 are very high order. Their ratio helps normalize the scale of these high-frequency components.
#    Useful for distinguishing digits that differ primarily in stroke endings or small loops.
X['high_freq_ratio'] = X['att45'] / (X['att46'] + 1e-8)

# 5. Sum of specific mid-range moments: Captures total 'mid-frequency' energy.
#    att20-att25 represent a specific band of frequency. Summing them gives a robust measure of this band's contribution.
#    Helps in distinguishing digits based on their mid-level structural complexity.
X['mid_band_energy'] = X['att20'] + X['att21'] + X['att22'] + X['att23'] + X['att24'] + X['att25']

# 6. Binary feature based on domain threshold for 'complexity':
#    If the detail-to-global ratio is high, the digit likely has more complex internal structure (like 8, 4, 7) vs simple (like 1, 0).
#    We use a fixed constant (median-like value estimated from domain knowledge of Zernike distributions) to create a binary flag.
#    Note: Since we cannot compute median on X, we use a standard heuristic value for such ratios if they were normalized, 
#    but here we use a simple threshold on the raw ratio to flag 'high complexity' digits.
#    A value > 1.0 suggests high-order moments are significant relative to low-order.
X['is_high_complexity'] = (X['detail_to_global_ratio'] > 1.0).astype(int)

# 7. Difference between high and very high order moments:
#    att40 and att47 represent different levels of detail. The difference highlights the 'tail' of the Zernike spectrum.
#    This can help distinguish digits that differ in their finest details.
X['tail_difference'] = X['att47'] - X['att40']

# 8. Product of lowest moments to capture basic orientation/size:
#    att1 and att2 are the first two moments. Their product creates a feature sensitive to the joint effect of these base components.
#    Often correlates with the basic aspect ratio or orientation of the digit.
X['base_orientation'] = X['att1'] * X['att2']

# Ensure no NaNs from division (though we added epsilon, this is a safety check)
X.replace([np.inf, -np.inf], np.nan, inplace=True)
X.fillna(0, inplace=True)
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
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PowerTransformer, RobustScaler, MinMaxScaler

# The action 'scaling_method' has been tried with:
# - RobustScaler + StandardScaler (0.8306)
# - PowerTransformer + StandardScaler (0.8238)
# - MinMaxScaler + StandardScaler (0.8144)

# To implement a substantively different scaling method, we will use a different approach.
# Since all previous attempts used a combination of two scalers, we will try a single, more sophisticated scaler.
# A good candidate is QuantileTransformer, which maps features to a uniform or normal distribution.
# This is different from the previous methods because it does not assume a specific distribution shape before scaling.
from sklearn.preprocessing import QuantileTransformer

model = Pipeline([
    ('scaler', QuantileTransformer(
        n_quantiles=1000,  # Number of quantiles to compute
        output_distribution='normal',  # Map to a normal distribution
        random_state=42
    )),
    ('classifier', LogisticRegression(max_iter=1000, C=1.0, solver='lbfgs', multi_class='auto', n_jobs=-1, random_state=42))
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
if len(y) != 1600 or _guard_counts != [153, 156, 157, 157, 158, 159, 161, 164, 165, 170]:
    raise RuntimeError(
        "ZMIANA ZADANIA: po wczytaniu danych jest " + str(len(y)) + " wierszy i liczności klas "
        + str(_guard_counts) + ", a dane wejściowe mają 1600 wierszy i liczności [153, 156, 157, 157, 158, 159, 161, 164, 165, 170]. "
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