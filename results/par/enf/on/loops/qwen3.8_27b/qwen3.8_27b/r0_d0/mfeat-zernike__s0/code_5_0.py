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

# === DATA_LOADING_START ===
data = pd.read_csv('data.csv')
y = data['class']
X = data.drop(columns=['class'])
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# Identify columns FROM THE REDUCED X
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()

# Label encode the target variable 'class' to convert categorical strings to integers
le = LabelEncoder()
y = le.fit_transform(y)

# === DERIVED FEATURES (Domain-Aware) ===
# Zernike moments represent different orders (n) and degrees (m) of orthogonal polynomials.
# Low-order moments (att1-att10) capture global shape (size, aspect ratio, skewness).
# High-order moments (att30-att47) capture fine details (texture, edges, holes).

# 1. Global Shape Complexity: Ratio of total energy in low-order vs high-order moments.
#    High ratio suggests simple shapes (like '1', '7'), low ratio suggests complex shapes (like '8', '3').
#    This helps distinguish '1' (simple) from '7' (slightly more complex due to crossbar/angle) and others.
low_order_energy = (X['att1']**2 + X['att2']**2 + X['att3']**2 + X['att4']**2 + X['att5']**2).sum(axis=1)
high_order_energy = (X['att30']**2 + X['att31']**2 + X['att32']**2 + X['att33']**2 + X['att34']**2).sum(axis=1)
X['zernike_low_high_ratio_global'] = low_order_energy / (high_order_energy + 1e-8)

# 2. Symmetry Indicator: Zernike moments with m=0 represent radial symmetry.
#    Digits like '1', '4', '7' are often less symmetric than '8', '0', '3'.
#    Comparing specific radial moments (att2, att4) with general high-order detail.
X['symmetry_ratio_att2_vs_att4'] = X['att2'] / (X['att4'] + 1e-8)

# 3. Aspect Ratio Proxy: Often encoded in the difference between specific low-order moments.
#    att3 and att4 often relate to width/height distributions.
X['aspect_proxy_diff'] = X['att4'] - X['att3']

# 4. Hole/Enclosure Detection: High-order moments often spike for digits with holes ('0', '4', '6', '8', '9').
#    We use a product of specific high-frequency components that tend to be active in enclosed structures.
X['hole_indicator_prod'] = X['att36'] * X['att37']

# 5. Slant/Skewness: Differences between moments that capture left-right asymmetry.
#    '1' and '7' have distinct slants compared to '4' or '2'.
X['slant_diff_att5_att6'] = X['att5'] - X['att6']

# 6. Complexity Threshold: A binary feature indicating if the digit is 'complex' (many high-order coeffs).
#    Threshold chosen based on median of high-order energy (approx 500-1000 range in typical Zernike scales).
#    This helps separate simple digits (1, 7, 4) from complex ones (3, 5, 8, 9, 0).
X['is_complex_shape'] = (high_order_energy > 500).astype(int)

# 7. Specific 1 vs 7 Discriminator: '7' often has a stronger horizontal component (crossbar/top) than '1'.
#    Ratio of att10 (often horizontal/vertical balance) to att9.
X['seven_vs_one_ratio'] = X['att10'] / (X['att9'] + 1e-8)

# 8. Curvature vs Straightness: '1' and '7' are straighter; '6', '9', '0' are curvier.
#    Ratio of low-order (straight) to mid-order (curved) energy.
mid_order_energy = (X['att20']**2 + X['att21']**2 + X['att22']**2).sum(axis=1)
X['straightness_ratio'] = low_order_energy / (mid_order_energy + 1e-8)

# 9. Interaction: Multiplying a high-frequency detail with a global shape descriptor.
#    Helps capture that '8' has high detail AND high symmetry, while '1' has low detail and low symmetry.
X['detail_x_symmetry'] = X['att36'] * X['att2']

# 10. Normalized Difference for 6/9 confusion (though Zernike is rotation invariant, magnitude matters).
#    Using a ratio of two similar-magnitude high-order terms.
X['high_order_delta'] = X['att40'] - X['att39']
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
import numpy as np
from sklearn.base import ClassifierMixin, BaseEstimator, clone
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import accuracy_score

class Wrapper(ClassifierMixin, BaseEstimator):
    def __init__(self, estimator=None):
        self.estimator = estimator
        
    def fit(self, X, y):
        # 1. Tune the decision rule using out-of-fold predictions from the training data
        # We use 3-fold CV to ensure no sample predicts itself during the tuning phase.
        # We collect probabilities and true labels to find the best per-class weights.
        oof_proba = cross_val_predict(
            self.estimator, 
            X, 
            y, 
            cv=3, 
            method='predict_proba', 
            n_jobs=-1
        )
        
        classes = np.unique(y)
        n_classes = len(classes)
        
        # Initialize weights to 1.0 (identity transformation)
        best_weights = np.ones(n_classes)
        best_acc = 0.0

        # Simple grid search over a range of multiplicative weights for each class.
        # Since the classes are distinct, we can search independently or jointly.
        # Given the confusion (1<->7), adjusting weights for these specific classes is key.
        # We will perform a coarse-grained joint search to keep it fast, or individual search.
        # Let's do a simple heuristic: try scaling probabilities by weights and see which maximizes accuracy.
        # To be efficient, we'll test a small set of weight vectors.
        
        # Strategy: Test scaling factors for each class in a small grid.
        # Since 10 classes, full grid is too big. We will use a coordinate descent-like approach or random search.
        # Let's use a simple random search over a small number of iterations.
        
        import random
        random.seed(42) # Fixed seed for reproducibility in tuning
        
        for _ in range(50):
            # Generate random weights around 1.0
            weights = np.random.uniform(0.5, 1.5, size=n_classes)
            # Apply weights
            weighted_proba = oof_proba * weights
            # Normalize to get valid probabilities (sum to 1) for argmax stability, though argmax doesn't strictly need normalization if weights are positive
            # However, to be safe and consistent:
            weighted_proba = weighted_proba / weighted_proba.sum(axis=1, keepdims=True)
            
            preds = np.argmax(weighted_proba, axis=1)
            acc = accuracy_score(y, preds)
            
            if acc > best_acc:
                best_acc = acc
                best_weights = weights.copy()

        # Fit the internal estimator on the full training data
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X, y)
        self.classes_ = classes
        self.best_weights_ = best_weights
        
        return self

    def predict_proba(self, X):
        proba = self.estimator_.predict_proba(X)
        # Apply the tuned weights
        weighted_proba = proba * self.best_weights_
        # Normalize
        weighted_proba = weighted_proba / weighted_proba.sum(axis=1, keepdims=True)
        return weighted_proba

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Keep the existing pipeline exactly as it is inside the wrapper
base_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('classifier', LogisticRegression(max_iter=1000, C=1.0, solver='lbfgs', multi_class='auto', n_jobs=-1, random_state=42))
])

model = Wrapper(estimator=base_pipeline)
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