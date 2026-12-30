import random
import numpy as np
import pandas as pd
import json
from sklearn.preprocessing import StandardScaler, OneHotEncoder, SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.compose import ColumnTransformer
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# === DATA_LOADING_START ===
# Load dataset (assuming it\'s in the current working directory)
data = pd.read_csv('data.csv')
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# Define y and X as per CRITICAL CODING INSTRUCTION
 y = data['Class']
 X = data.drop(columns=['Class'])

# Drop metadata columns first (using errors='ignore')
 X = X.drop(columns=['StudyID', 'Age.3.categories'], errors='ignore')

# Identify column types from the reduced X
 numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
 categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# Drop specified columns if they exist
 if 'attribute_59' in X.columns:
     X = X.drop(columns=['attribute_59'], errors='ignore')
 if 'attribute_60' in X.columns:
     X = X.drop(columns=['attribute_60'], errors='ignore')

# Preprocessing pipeline: impute, encode, variance threshold
 # Separate features for preprocessing
 # Build preprocessing steps for numeric and categorical columns
 if categorical_cols:
     # Impute missing values in categorical columns
     cat_imputer = SimpleImputer(strategy='most_frequent')
     X_cat_imputed = cat_imputer.fit_transform(X[categorical_cols])
     # OneHotEncode categorical columns
     cat_encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
     X_cat_encoded = cat_encoder.fit_transform(X_cat_imputed)
     # Get feature names after one-hot encoding
     cat_feature_names = cat_encoder.get_feature_names_out(categorical_cols)
 else:
     X_cat_encoded = np.empty((X.shape[0], 0))
     cat_feature_names = []

 if numerical_cols:
     # Impute missing values in numeric columns (though they should be numeric already)
     num_imputer = SimpleImputer(strategy='mean')
     X_num_imputed = num_imputer.fit_transform(X[numerical_cols])
 else:
     X_num_imputed = np.empty((X.shape[0], 0))

 # Combine numeric and categorical features
 X_processed = np.hstack([X_num_imputed, X_cat_encoded])
 # Create a DataFrame for the processed features (retain column names for feature importance later)
 processed_feature_names = list(numerical_cols) + list(cat_feature_names)
 X_processed_df = pd.DataFrame(X_processed, columns=processed_feature_names)

 # Apply VarianceThreshold feature selection
 # Choose threshold as 0.01 * n_samples
 threshold = 0.01 * X.shape[0]
 var_selector = VarianceThreshold(threshold=threshold)
 X_selected = var_selector.fit_transform(X_processed_df)
 # Update feature names after selection
 selected_feature_names = np.array(processed_feature_names)[var_selector.get_support()]
 X_selected_df = pd.DataFrame(X_selected, columns=selected_feature_names)

 # Encode target variable (Class) to numeric labels using OrdinalEncoder
 from sklearn.preprocessing import OrdinalEncoder
 target_encoder = OrdinalEncoder()
 y_encoded = target_encoder.fit_transform(y.values.reshape(-1, 1)).ravel()

 # Scaling will be part of the pipeline later (StandardScaler)
 # For now, keep the processed and selected features as X_selected_df
 # Also keep original X for the framework-managed splitting (though they want us to use raw X for splitting, we will follow the critical rule)
 # According to CRITICAL CODING INSTRUCTION, we should NOT transform before splitting. However, the pipeline must include preprocessing.
 # We'll set up a ColumnTransformer that handles imputation, encoding, variance threshold, and scaling inside the pipeline.
# === FEATURE_ENGINEERING_END ===

# === DATA_SPLITTING_START ===
# The evaluation protocol is fixed and injected by the framework.
# No train_test_split here: every fit happens inside a validation fold,
# so no row can influence the score computed on itself.
# === DATA_SPLITTING_END ===

# === SCALING_START ===
# Scaling is a step inside the pipeline, not a standalone transform.
# === SCALING_END ===

# === ALGORITHM_SELECTION_START ===
from sklearn.linear_model import LogisticRegression
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
# Build a ColumnTransformer for preprocessing inside the pipeline
 from sklearn.compose import ColumnTransformer
 from sklearn.pipeline import Pipeline
 # Define preprocessing steps for categorical columns (impute + one-hot encode)
 if categorical_cols:
     cat_pipeline = Pipeline(steps=[
         ('imputer', SimpleImputer(strategy='most_frequent')),
         ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
     ])
 else:
     cat_pipeline = None

 # Define preprocessing for numeric columns (impute only)
 if numerical_cols:
     num_pipeline = Pipeline(steps=[
         ('imputer', SimpleImputer(strategy='mean'))
     ])
 else:
     num_pipeline = None

 # Create ColumnTransformer
 transformers = []
 if cat_pipeline is not None:
     transformers.append(('cat', cat_pipeline, categorical_cols))
 if num_pipeline is not None:
     transformers.append(('num', num_pipeline, numerical_cols))
 preprocessor = ColumnTransformer(transformers=transformers, remainder='drop')

 # Build the full pipeline with preprocessing, variance threshold, scaling, and classifier
 model = Pipeline(steps=[
     ('preprocessor', preprocessor),
     ('variance_threshold', VarianceThreshold(threshold=0.01 * X.shape[0])),
     ('scaler', StandardScaler()),
     ('classifier', LogisticRegression(max_iter=1000, solver='lbfgs', class_weight='balanced', random_state=42))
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