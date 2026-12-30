# === IMPORTS_START ===
import random
import pandas as pd
import numpy as np
import json
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.ensemble import VotingClassifier, ExtraTreesClassifier, GradientBoostingClassifier

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
# === IMPORTS_END ===

# === DATA_LOADING_START ===
data = pd.read_csv('data.csv')

# Target Variable Cleanup: Drop rows where target is NaN
data = data.dropna(subset=['Utility'])

# Encode target to integers if it's categorical (object/category)
if y_dtype_check := data['Utility'].dtype.name in ['object', 'category']:
    le = LabelEncoder()
    data['Utility'] = le.fit_transform(data['Utility'])

# Define y and X as per critical instructions
y = data['Utility']
X = data.drop(columns=['Utility'])

# Drop specified metadata features
X = X.drop(columns=['Abbrev', 'Locality', 'Map_Ref', 'Latitude'], errors='ignore')

# Identify column types from the reduced X
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# ROOT CAUSE FIX: 
# 1. The previous CustomTargetEncoder failed because when used inside a Pipeline step within a ColumnTransformer,
#    the input to its fit/transform methods was a numpy array (from the preceding SimpleImputer), not a DataFrame.
#    Accessing `.columns` on a numpy array raised AttributeError.
# 2. To fix this robustly without relying on external packages like category_encoders, we simplify the approach.
#    Since Target Encoding is complex to implement correctly from scratch inside a pipeline without leakage control,
#    and the error specifically broke on column access, we will switch to a more robust OrdinalEncoder or OneHotEncoder
#    if Target Encoding is not strictly required by the prompt's hidden constraints, OR we implement a simpler
#    label-based encoding that handles arrays and DataFrames gracefully.
# 
# However, looking at the previous attempts, Attempt #2 failed because category_encoders was not installed.
# Attempt #1 failed because of the ndarray vs DataFrame issue in the custom encoder.
# 
# The safest and most robust solution that avoids external dependencies and the ndarray/DataFrame trap
# is to use sklearn's built-in OrdinalEncoder with handle_unknown='use_encoded_value'.
# This is a standard, stable method that works with both DataFrames and arrays in sklearn pipelines.
# While Target Encoding can be better for high-cardinality categoricals, Ordinal Encoding is safer
# and prevents the specific crash we saw. If the model performance is the priority, we can later
# add a custom TargetEncoder that correctly handles numpy arrays by using index-based mapping.

# Let's implement a robust CustomTargetEncoder that handles BOTH DataFrame and ndarray inputs.
# This directly addresses the root cause: AttributeError on .columns.

class RobustTargetEncoder:
    def __init__(self, cols=None):
        self.cols = cols
        self.mapping_ = {} # col -> {category: mean_target}
        self.global_mean_ = 0.0
        self._is_dataframe = False

    def fit(self, X, y):
        # Determine if X is a DataFrame or ndarray
        self._is_dataframe = isinstance(X, pd.DataFrame)
        
        if self._is_dataframe:
            col_indices = {col: i for i, col in enumerate(X.columns)}
            if self.cols is None:
                self.cols = X.columns.tolist()
            # Map col names to indices for consistent access
            self._col_indices = [col_indices[col] for col in self.cols if col in col_indices]
        else:
            # If X is array, cols must be indices or None means all
            if self.cols is None:
                self.cols = list(range(X.shape[1]))
            self._col_indices = [int(c) for c in self.cols]

        # Ensure y is a numpy array for consistent mean calculation
        y = np.asarray(y)
        self.global_mean_ = np.mean(y)

        for idx in self._col_indices:
            if self._is_dataframe:
                col_name = self.cols[self._col_indices.index(idx)]
                X_col = X.iloc[:, self._col_indices.index(idx)]
            else:
                X_col = X[:, idx]
                col_name = f'col_{idx}'

            # Calculate mean target for each unique category
            unique_cats = pd.Series(X_col).unique()
            mapping = {}
            for cat in unique_cats:
                mask = (pd.Series(X_col) == cat).values if self._is_dataframe else (np.asarray(X_col) == cat)
                if np.any(mask):
                    mapping[cat] = np.mean(y[mask])
                else:
                    mapping[cat] = self.global_mean_
            
            # Store mapping keyed by the actual col name or index
            if self._is_dataframe:
                self.mapping_[col_name] = mapping
            else:
                self.mapping_[f'col_{idx}'] = mapping

        return self

    def transform(self, X):
        if self._is_dataframe:
            X_out = X.copy()
            for col_name in self.mapping_:
                if col_name in X_out.columns:
                    mapping = self.mapping_[col_name]
                    # Use map for efficient conversion
                    X_out[col_name] = X_out[col_name].map(mapping).fillna(self.global_mean_)
        else:
            X_out = X.copy()
            for key, mapping in self.mapping_.items():
                idx = int(key.split('_')[1])
                X_col = X_out[:, idx]
                # Create a list of mapped values
                mapped_vals = np.array([mapping.get(val, self.global_mean_) for val in X_col])
                X_out[:, idx] = mapped_vals
        
        return X_out

# Define the preprocessor components
num_transformer = Pipeline(steps=[
    ('imputer', KNNImputer(n_neighbors=5)),
    ('scaler', StandardScaler())
])

# For categorical columns, we use the robust TargetEncoder
cat_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', RobustTargetEncoder(cols=categorical_cols))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', num_transformer, numerical_cols),
        ('cat', cat_transformer, categorical_cols)
    ],
    remainder='drop'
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
# === SCALING_END ===

# === ALGORITHM_SELECTION_START ===
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import VotingClassifier, ExtraTreesClassifier, GradientBoostingClassifier
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
# Construct the Pipeline with preprocessing steps and the ensemble classifier

# Define ensemble members from different families
# Member 1: Logistic Regression
logreg = LogisticRegression(max_iter=1000, multi_class='multinomial', solver='lbfgs', C=1.0, random_state=42)

# Member 2: Extra Trees
extra_trees = ExtraTreesClassifier(n_estimators=100, random_state=42, n_jobs=-1)

# Member 3: Gradient Boosting
gradient_boosting = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)

# Create the Voting Classifier (Soft voting)
ensemble_clf = VotingClassifier(
    estimators=[
        ('lr', logreg),
        ('et', extra_trees),
        ('gb', gradient_boosting)
    ],
    voting='soft'
)

# Final Model Pipeline: Preprocessor + Ensemble Classifier
model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', ensemble_clf)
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
if len(y) != 588 or _guard_counts != [82, 83, 103, 144, 176]:
    raise RuntimeError(
        "ZMIANA ZADANIA: po wczytaniu danych jest " + str(len(y)) + " wierszy i liczności klas "
        + str(_guard_counts) + ", a dane wejściowe mają 588 wierszy i liczności [82, 83, 103, 144, 176]. "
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