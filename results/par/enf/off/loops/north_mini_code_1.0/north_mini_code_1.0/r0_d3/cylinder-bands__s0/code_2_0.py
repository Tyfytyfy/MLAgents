import random
import numpy as np
import pandas as pd
import json
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# === DATA_LOADING_START ===
data = pd.read_csv('data.csv')
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# 1. Target cleanup: drop rows where band_type is NaN
if 'band_type' in data.columns:
    data = data.dropna(subset=['band_type'])

# 2. Define y and X
y = data['band_type']
X = data.drop(columns=['band_type'], errors='ignore')

# 3. Drop metadata columns as per rule (example columns, adjust as needed)
metadata_cols = ['StudyID', 'Age.3.categories']
X = X.drop(columns=[c for c in metadata_cols if c in X.columns], errors='ignore')
if 'band_type' in data.columns:
    data = data.drop(columns=[c for c in metadata_cols if c in data.columns], errors='ignore')

# 4. Identify column types after dropping
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# 5. Prepare preprocessing pipelines for numeric and categorical features
numeric_transformer = Pipeline(steps=[
    ('imputer', KNNImputer(n_neighbors=5)),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numerical_cols),
        ('cat', categorical_transformer, categorical_cols)
    ])

# 6. Encode target if needed
le = None
if y.dtype == 'object':
    le = LabelEncoder()
    y = le.fit_transform(y)
# === FEATURE_ENGINEERING_END ===

# === DATA_SPLITTING_START ===
# The evaluation protocol is fixed and injected by the framework.
# No train_test_split here: every fit happens inside a validation fold,
# so no row can influence the score computed on itself.
# === DATA_SPLITTING_END ===

# === SCALING_START ===
# Scaling is handled inside numeric_transformer step of preprocessor
# === SCALING_END ===

# === ALGORITHM_SELECTION_START ===
from sklearn.ensemble import RandomForestClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import cross_val_predict
from sklearn.ensemble import RandomForestClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
import numpy as np

class Wrapper(ClassifierMixin, BaseEstimator):
    def __init__(self, estimator=None, threshold_low=0.2, threshold_high=0.8, class_weights=None, random_state=None):
        self.estimator = estimator
        self.threshold_low = threshold_low
        self.threshold_high = threshold_high
        self.class_weights = class_weights
        self.random_state = random_state
        self.tuned_thresholds_ = None
        self.tuned_weights_ = None
        self.classes_ = None

    def fit(self, X, y):
        if self.estimator is None:
            raise ValueError("estimator must be provided")
        X = np.asarray(X)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        n_classes = len(self.classes_)
        if n_classes == 2:
            # Użyj cross_val_predict do uzyskania probabilitet bez dostrzegania samej siebie
            proba_pred = cross_val_predict(self.estimator, X, y, cv=3, method='predict_proba', n_jobs=-1)
            # Dla binarnych klas, użyj drugiej kolumny (przypuszczalnie klasa pozytywna)
            if proba_pred.shape[1] == 2:
                proba_pos = proba_pred[:, 1]
            else:
                proba_pos = proba_pred.ravel()
            y_true = y
            # Dostosuj progi: dla każdej klasy oblicz optymalne progi ROC-AUC (lub użyj F1), tutaj używam F1
            from sklearn.metrics import roc_curve, auc
            fpr, tpr, thresholds = roc_curve(y_true, proba_pos)
            # Prosty wybór progu: gdzie F1 jest maksymalne (lub użyj domyślnego 0.5)
            # Symuluj F1 dla każdego progu:
            best_thr = 0.5
            best_f1 = 0.0
            for thr in thresholds:
                y_pred_thr = (proba_pos >= thr).astype(int)
                tp = np.sum((y_pred_thr == 1) & (y_true == 1))
                fp = np.sum((y_pred_thr == 1) & (y_true == 0))
                fn = np.sum((y_pred_thr == 0) & (y_true == 1))
                prec = tp / (tp + fp) if (tp + fp) > 0 else 0
                rec = tp / (tp + fn) if (tp + fn) > 0 else 0
                f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
                if f1 > best_f1:
                    best_f1 = f1
                    best_thr = thr
            self.tuned_thresholds_ = {'class_0': 1 - best_thr, 'class_1': best_thr}
            # Użyj zbalansowanych wag, jeśli podano; w przeciwnym razie domyślne
            if self.class_weights is None:
                self.tuned_weights_ = {0: 1.0, 1: 1.0}
            else:
                self.tuned_weights_ = self.class_weights
        else:
            # Dla wieloklasowych danych, użyj progu dla każdej klasy na podstawie skali
            # w prostym przypadku, użyj wielokrotnego porównania binarniego
            proba_pred = cross_val_predict(self.estimator, X, y, cv=3, method='predict_proba', n_jobs=-1)
            # Użyj średniej ważonej predykcji probabilistycznej dla każdej klasy
            # Ustaw progi: klasyfikuj jako i, jeśli prawdopodobieństwo >= threshold_high, jako 0, jeśli <= threshold_low, w przeciwnym razie najbliższa klasa
            self.tuned_thresholds_ = {i: {'low': self.threshold_low, 'high': self.threshold_high} for i in range(n_classes)}
            if self.class_weights is None:
                self.tuned_weights_ = {i: 1.0 for i in range(n_classes)}
            else:
                self.tuned_weights_ = self.class_weights
        # Przeskocz do fit() oryginalnego modelu na wszystkich danych
        self.estimator.fit(X, y)
        return self

    def predict_proba(self, X):
        X = np.asarray(X)
        proba = self.estimator.predict_proba(X)
        n_classes = proba.shape[1]
        if n_classes == 2:
            # Zastosuj dostosowany próg dla klasy pozytywnej
            thr = self.tuned_thresholds_['class_1']
            # Przelicz kolumny, aby odzwierciedlić wagę klasy (proste mnożenie)
            if self.tuned_weights_:
                w0, w1 = self.tuned_weights_.get(0, 1.0), self.tuned_weights_.get(1, 1.0)
                proba[:, 1] = proba[:, 1] * w1
                proba[:, 0] = proba[:, 0] * w0
                # Renormalizuj
                proba = proba / proba.sum(axis=1, keepdims=True)
            # Zastosuj próg: jeśli prawdopodobieństwo >= thr, przypisz do klasy 1, w przeciwnym razie do 0
            # Zachowaj prawdopodobieństwa odpowiednio
            proba[:, 0] = np.where(proba[:, 1] >= thr, 0.0, proba[:, 0])
            proba[:, 1] = np.where(proba[:, 1] >= thr, 1.0, proba[:, 1])
            # Renormalizuj
            proba = proba / proba.sum(axis=1, keepdims=True)
        else:
            # Wielokrotne klasy: użyj progów
            # Dla każdej próbki, wybierz klasę z najwyższym prawdopodobieństwem, jeśli jest powyżej progu wysokiego, w przeciwnym razie najniższego, w przeciwnym razie najbliższej klasy
            # W prostym przypadku, użyj najwyższego prawdopodobieństwa (bezwzględny argmax) – tutaj zachowujemy oryginalne proba
            pass
        return proba

    def predict(self, X):
        proba = self.predict_proba(X)
        if proba.shape[1] == 2:
            return (proba[:, 1] >= self.tuned_thresholds_['class_1']).astype(int)
        else:
            return np.argmax(proba, axis=1)

# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
from sklearn.ensemble import RandomForestClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

# Użyj wcześniej zdefiniowanej klasy Wrapper
model = Wrapper(estimator=ImbPipeline(steps=[
    ('preprocessor', preprocessor),
    ('sampler', SMOTE(random_state=RANDOM_SEED)),
    ('classifier', RandomForestClassifier(n_estimators=200, random_state=RANDOM_SEED, class_weight='balanced', n_jobs=-1))
]), threshold_low=0.2, threshold_high=0.8, class_weights=None, random_state=RANDOM_SEED)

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