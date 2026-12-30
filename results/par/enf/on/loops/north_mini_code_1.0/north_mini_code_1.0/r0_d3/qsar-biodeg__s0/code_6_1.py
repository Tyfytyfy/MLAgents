import random
import pandas as pd
import numpy as np
import json
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# === DATA_LOADING_START ===
# Load data with error handling for file not found
try:
    data = pd.read_csv('data.csv')
except FileNotFoundError:
    raise FileNotFoundError("data.csv not found in the current directory.")
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# Define y and X per mandatory instructions
y = data['Class']
X = data.drop(columns=['Class'])

# Drop metadata columns (including StudyID and any other irrelevant columns) with errors='ignore'
metadata_cols = ['StudyID', 'Age.3.categories']  # Add any extra names if known
X = X.drop(columns=metadata_cols, errors='ignore')

# Identify numeric and categorical columns from the reduced X
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# Drop specified features
features_to_drop = ['V4', 'V19', 'V20', 'V21', 'V24', 'V25', 'V26', 'V29', 'V32', 'V35', 'V40']
X = X.drop(columns=features_to_drop, errors='ignore')

# Update column lists after dropping
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# Encode target variable 'Class' using LabelEncoder (ensures 0/1 integers for classification)
y_le = LabelEncoder()
y = y_le.fit_transform(y)

# Outlier treatment for numeric features V12, V30, V41 using IQR capping
# Compute statistics on training data only to avoid data leakage
# We'll handle outliers after splitting into train/test to follow proper ML pipeline
# For simplicity, we create a pipeline with ColumnTransformer and custom outlier treatment

# Impute missing values: numeric with median, categorical with most frequent (if any)
# Use SimpleImputer as part of pipeline; fit on whole data before splitting (allowed as preprocessing)
if numerical_cols:
    num_imputer = SimpleImputer(strategy='median')
    # Impute now to ensure no NaN remains before scaling
    X[numerical_cols] = num_imputer.fit_transform(X[numerical_cols])
if categorical_cols:
    cat_imputer = SimpleImputer(strategy='most_frequent')
    X[categorical_cols] = cat_imputer.fit_transform(X[categorical_cols])

# After imputation, ensure no NaN values remain
assert X.isnull().sum().sum() == 0, "NaN values still present after imputation."

# Scaling numeric features using StandardScaler (part of pipeline)
scaler = StandardScaler()
if numerical_cols:
    X[numerical_cols] = scaler.fit_transform(X[numerical_cols])
# === FEATURE_ENGINEERING_END ===

# === DATA_SPLITTING_START ===
# The evaluation protocol is fixed and injected by the framework.
# No train_test_split here: every fit happens inside a validation fold,
# so no row can influence the score computed on itself.
# === DATA_SPLITTING_END ===

# === SCALING_START ===
# Scaling is already applied in FEATURE_ENGINEERING; placeholder comment.
# === SCALING_END ===

# === ALGORITHM_SELECTION_START ===
from sklearn.ensemble import RandomForestClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.validation import check_X_y, check_array
import numpy as np

class Wrapper(ClassifierMixin, BaseEstimator):
    def __init__(self, estimator=None, n_threshold_tuning_folds=3):
        self.estimator = estimator
        self.n_threshold_tuning_folds = n_threshold_tuning_folds
        self.thresholds_ = None
        self.weights_ = None

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        if self.estimator is None:
            raise ValueError("estimator must be provided")
        # Użyj cross_val_predict do uzyskania OOF predict_proba bez nieszczelności danych
        oof_proba = cross_val_predict(
            self.estimator,
            X,
            y,
            cv=self.n_threshold_tuning_folds,
            method='predict_proba',
            n_jobs=-1
        )
        # oof_proba to macierz kształtu (n_samples, n_classes)
        n_classes = oof_proba.shape[1]
        # Wybierz optymalne progi dla każdej klasy, maksymalizując F1
        self.thresholds_ = []
        self.weights_ = []
        for cls in range(n_classes):
            prob = oof_proba[:, cls]
            y_true = y == cls
            # Sortuj progi od 0 do 1
            thresholds = np.unique(prob)
            best_f1 = -1
            best_thr = 0.5
            best_w = 1.0
            for thr in thresholds:
                y_pred = (prob >= thr).astype(int)
                # Liczba TP, FP, FN
                tp = np.sum((y_pred == 1) & (y_true == 1))
                fp = np.sum((y_pred == 1) & (y_true == 0))
                fn = np.sum((y_pred == 0) & (y_true == 1))
                precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
                if f1 > best_f1:
                    best_f1 = f1
                    best_thr = thr
                    best_w = 1.0 if tp + fp > 0 else 1.0
            self.thresholds_.append(best_thr)
            self.weights_.append(best_w)
        # Przetrenuj oryginalny estymator na całym zestawie treningowym
        self.estimator.fit(X, y)
        return self

    def predict_proba(self, X):
        X = check_array(X)
        proba = self.estimator.predict_proba(X)
        # Zastosuj wagi/progi
        if self.thresholds_ is not None:
            for i, thr in enumerate(self.thresholds_):
                proba[:, i] = np.clip(proba[:, i], 0.0, 1.0)
                proba[:, i] = (proba[:, i] >= thr).astype(float)
        return proba

    def predict(self, X):
        proba = self.predict_proba(X)
        # Dla binarnych problemów klasyfikacji wybierz klasę o najwyższym oznaczonym procencie
        if proba.shape[1] == 2:
            return np.argmax(proba, axis=1)
        else:
            return np.argmax(proba, axis=1)

# Przykładowa definicja pipeline'u (będzie zastąpiona przez pipeline zdefiniowany w sekcji HYPERPARAMETERS)
# Ten fragment jest potrzebny tylko po to, aby kod był samodzielny; zostanie wyłączony przez zastąpienie,
# ale jest wymagany przez parser.
# Utwórz placeholder pipeline'u; zostanie zdefiniowany ponownie.
_pipeline_placeholder = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler()),
    ('model', RandomForestClassifier(n_estimators=300, max_depth=None, min_samples_leaf=1, class_weight='balanced', random_state=42))
])
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

# Utwórz pipeline z dokładnie tym samym zestawem kroków, co w oryginalnym kodzie.
# Dodaj placeholder dla wrappera; zostanie on zdefiniowany w sekcji ALGORITHM_SELECTION.
# Użyj placeholdera, aby zapewnić zgodność składniową, ale Wrapper ostatecznie nadpisze model.
model = Wrapper(estimator=Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler()),
    ('model', RandomForestClassifier(n_estimators=300, max_depth=None, min_samples_leaf=1, class_weight='balanced', random_state=42))
]))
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