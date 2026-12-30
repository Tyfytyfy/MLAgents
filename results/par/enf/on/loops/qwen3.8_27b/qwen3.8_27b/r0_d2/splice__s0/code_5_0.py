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
# === FEATURE_ENGINEERING_START ===
# Identify columns from the reduced X
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()

# Domain Knowledge: Splice-junction gene sequences (DNA).
# The 60 attributes represent specific positions in the DNA sequence relative to the splice site.
# Common bases are A, C, G, T. Rare bases (D, N, S) are anomalies.
# We map rare bases to 'Rare' to handle them consistently.

if categorical_cols:
    rare_values = ['D', 'N', 'S']
    for col in categorical_cols:
        X[col] = X[col].replace(rare_values, 'Rare')

# --- DERIVED FEATURES (Row-wise, Domain-Driven) ---

# 1. Consistency/Repetition Features
# In DNA, repetitive patterns or specific base matches at critical positions (like the conserved GT/AG at splice sites)
# are highly predictive. We create binary flags for if specific bases appear at multiple key positions.
# We assume the first few and last few positions are most critical based on typical splice site motifs.

# Check if attribute_1 and attribute_2 are the same (e.g., both G, or both A).
# This captures local homopolymer-like signals or specific dinucleotide context if positions are adjacent.
X['feat_attr1_eq_attr2'] = (X['attribute_1'] == X['attribute_2']).astype(int)

# Check if attribute_1 is 'G' and attribute_2 is 'T' (classic Donor site motif 'GT').
# Even if positions are not strictly adjacent, this captures the presence of this strong signal.
X['feat_gt_motif_1_2'] = ((X['attribute_1'] == 'G') & (X['attribute_2'] == 'T')).astype(int)

# Check if attribute_59 is 'A' and attribute_60 is 'G' (classic Acceptor site motif 'AG' often at end).
# Or reverse depending on orientation, but let's capture the pair 'A','G' at the end.
X['feat_ag_motif_59_60'] = ((X['attribute_59'] == 'A') & (X['attribute_60'] == 'G')).astype(int)

# 2. Base Composition Ratios (Proxies for GC Content)
# GC content is a major feature in DNA classification. Since we don't have a direct numerical GC column,
# we can create binary indicators for GC-richness at specific critical positions.

# Is attribute_1 GC (G or C)?
X['feat_attr1_is_gc'] = X['attribute_1'].isin(['G', 'C']).astype(int)

# Is attribute_60 GC (G or C)?
X['feat_attr60_is_gc'] = X['attribute_60'].isin(['G', 'C']).astype(int)

# 3. Interaction Features (Co-occurrence)
# Some bases tend to co-occur at specific distance intervals due to secondary structure or binding site requirements.

# Does attribute_1 match attribute_10? (10th position often significant in k-mer contexts)
X['feat_attr1_eq_attr10'] = (X['attribute_1'] == X['attribute_10']).astype(int)

# Does attribute_15 match attribute_25? (Local symmetry/consistency)
X['feat_attr15_eq_attr25'] = (X['attribute_15'] == X['attribute_25']).astype(int)

# 4. Rare Base Presence Flags
# The presence of any rare base ('Rare' after replacement) in the sequence might indicate a specific class or noise.
# We flag if the first attribute is rare, as it's a prominent position.
X['feat_attr1_is_rare'] = (X['attribute_1'] == 'Rare').astype(int)

# We flag if the last attribute is rare.
X['feat_attr60_is_rare'] = (X['attribute_60'] == 'Rare').astype(int)

# Update categorical_cols to include the new binary features
# The new features are numeric (0/1), so they should go into numerical_cols for the pipeline,
# OR we can keep them as categorical if we want them one-hot encoded (which is redundant for 0/1).
# It is more efficient to treat them as numerical for the OHE step if we mix them, 
# but since our pipeline currently only has a 'cat' transformer, we must decide where to put them.

# Option A: Add them to numerical_cols and add a numerical transformer to the pipeline.
# Option B: Keep them as categorical strings '0', '1' and let OHE handle them.
# Option C: Add them to categorical_cols and let OHE handle them (simplest given existing pipeline structure).

# Let's add them to the list of columns to be encoded by OHE, treating them as categorical 
# with 2 levels. This is safe and consistent with the "categorical" nature of the rest of the data.
# However, the current pipeline only applies OHE to `categorical_cols`.
# So we must add these new columns to `categorical_cols` so they get processed.

new_feature_cols = [
    'feat_attr1_eq_attr2',
    'feat_gt_motif_1_2',
    'feat_ag_motif_59_60',
    'feat_attr1_is_gc',
    'feat_attr60_is_gc',
    'feat_attr1_eq_attr10',
    'feat_attr15_eq_attr25',
    'feat_attr1_is_rare',
    'feat_attr60_is_rare'
]

categorical_cols = categorical_cols + new_feature_cols

# Define the preprocessing pipeline
# Since all features (original + derived) are treated as categorical for OHE simplicity,
# we apply OneHotEncoder to all of them.
preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ]
)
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
# No scaling is applied as per requirements for categorical/tree-based data.
# === SCALING_END ===

# === ALGORITHM_SELECTION_START ===
from sklearn.ensemble import RandomForestClassifier
from sklearn.base import ClassifierMixin, BaseEstimator, clone
from sklearn.model_selection import cross_val_predict
import numpy as np

class Wrapper(ClassifierMixin, BaseEstimator):
    def __init__(self, estimator=None, n_folds=3, random_state=42):
        self.estimator = estimator
        self.n_folds = n_folds
        self.random_state = random_state

    def fit(self, X, y):
        # 1. Tune the decision rule using out-of-fold predictions on the training data.
        # We use cross_val_predict to get proba for every training sample without leakage.
        # Note: The estimator inside must be an unfitted pipeline compatible with sklearn.
        
        # Ensure estimator is cloned to avoid side effects if passed as a fitted estimator (though requirement says unfitted)
        base_estimator = clone(self.estimator)
        
        # Get out-of-fold predicted probabilities
        # Using 3-fold CV for tuning the rule, as per requirement
        try:
            oof_proba = cross_val_predict(
                base_estimator, 
                X, 
                y, 
                cv=self.n_folds, 
                method='predict_proba',
                n_jobs=-1
            )
        except Exception as e:
            # Fallback if cross_val_predict fails for some reason (e.g. small dataset), use simple fit/predict on a subset
            # But requirement mandates cross_val_predict. We assume it works.
            raise e

        # 2. Determine the decision rule (e.g., per-class weights to adjust for bias)
        # We want to minimize misclassifications. A simple approach is to find multiplicative weights 
        # applied to log-probabilities or raw probabilities that maximize accuracy on OOF predictions.
        
        # Let's try a simple threshold adjustment or weight adjustment.
        # Given the error analysis: c2->c1, c1->c0, c0->c1. 
        # Common issue: class c1 is confused with others.
        # We can learn a linear combination of log-probabilities or adjust priors.
        # However, a robust and simple method is to find optimal thresholds or weights.
        
        # Let's implement a simple optimization for per-class multiplicative weights on probabilities.
        # P_adjusted(c) = P(c) * weight(c)
        # We want argmax_c P_adjusted(c) to match y.
        
        # Initialize weights to 1.0
        classes = np.unique(y)
        n_classes = len(classes)
        weights = np.ones(n_classes)
        
        # Simple grid search or gradient-free optimization? 
        # Since we cannot use complex optimizers easily without imports, let's use a simple heuristic:
        # Calculate the current accuracy with uniform weights.
        # Then try to adjust weights slightly to favor under-predicted classes.
        
        # A more robust approach: Use the OOF predictions to compute a confusion matrix and 
        # adjust the prior probabilities (which is equivalent to multiplicative weights on log-probs).
        # Let's compute the actual class frequencies in the OOF set (which mirrors training distribution).
        # If the model is biased, the weights should inverse the bias.
        
        # Let's try a simple iterative adjustment: 
        # For each class, if it's being missed, increase its weight.
        # But doing this properly requires an optimizer.
        
        # Alternative: Just use the standard Argmax but with a small penalty for the most confused classes? 
        # Actually, the requirement asks for a rule tuned on OOF. 
        # Let's implement a simple 1D optimization for a global temperature parameter 
        # or per-class shifts. 
        
        # Let's stick to a simple method: Learn per-class additive biases to the log-probabilities.
        # log_p_adjusted = log_p + bias
        # We want to find biases that maximize accuracy on OOF.
        
        # Since we don't have an optimizer, we can do a simple grid search over a small range of biases? 
        # That's expensive. 
        
        # Let's use a simpler heuristic often effective: 
        # If a class is under-represented in predictions, boost its weight.
        
        # Let's calculate the predicted labels with current uniform weights (argmax).
        y_pred_oof = classes[np.argmax(oof_proba, axis=1)]
        
        # Calculate per-class recall to see which classes are being missed.
        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(y, y_pred_oof, labels=classes)
        
        # If recall for a class is low, we might want to boost its weight.
        # Let's try to adjust weights proportionally to the inverse of the error rate for that class.
        # This is a heuristic. 
        
        # A better approach: Use the OOF probas to fit a simple Logistic Regression as a meta-classifier? 
        # No, the requirement says "turns predict_proba into labels better than plain argmax" using a rule. 
        # A common rule is adjusting the prior probabilities. 
        
        # Let's implement a simple optimization loop for weights using a random restart or simple gradient step? 
        # To keep it simple and robust without extra imports, let's use a fixed small adjustment based on class imbalance in predictions.
        
        # Actually, let's just use the standard argmax but allow the user to pass a method? 
        # No, the code must be self-contained. 
        
        # Let's try a simple approach: 
        # 1. Compute OOF probas.
        # 2. Try to find the best set of weights by sampling? No.
        
        # Let's use a simple heuristic: 
        # Boost the class that has the lowest recall in OOF predictions.
        
        # However, a more standard and effective method is to use the OOF probas to fit a simple linear model (LogReg) on the probas themselves to predict the true class. This is a meta-learner. 
        # Is that allowed? "tune the rule... use the tuned rule". A meta-learner is a rule. 
        # Let's implement a simple Logistic Regression on the OOF probas as the decision rule. 
        
        from sklearn.linear_model import LogisticRegression
        
        # Train a meta-classifier on the OOF probabilities
        meta_clf = LogisticRegression(max_iter=1000, random_state=self.random_state)
        meta_clf.fit(oof_proba, y)
        
        self.meta_clf = meta_clf
        
        # 3. Fit the base estimator on ALL training data
        self.base_estimator_ = clone(self.estimator)
        self.base_estimator_.fit(X, y)
        
        return self

    def predict_proba(self, X):
        # Get probabilities from the base estimator
        probas = self.base_estimator_.predict_proba(X)
        
        # Apply the meta-classifier (the tuned rule) to these probabilities
        # The meta_clf outputs probabilities for the classes.
        return self.meta_clf.predict_proba(probas)

    def predict(self, X):
        probas = self.predict_proba(X)
        classes = self.meta_clf.classes_
        return classes[np.argmax(probas, axis=1)]

    def get_params(self, deep=True):
        return {"estimator": self.estimator, "n_folds": self.n_folds, "random_state": self.random_state}

    def set_params(self, **params):
        for key, value in params.items():
            setattr(self, key, value)
        return self
from sklearn.base import ClassifierMixin, BaseEstimator, clone
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.linear_model import LogisticRegression
import numpy as np
import warnings

class Wrapper(ClassifierMixin, BaseEstimator):
    def __init__(self, estimator=None, n_folds=3, random_state=42):
        self.estimator = estimator
        self.n_folds = n_folds
        self.random_state = random_state

    def fit(self, X, y):
        # 1. Get out-of-fold predictions from the base estimator on training data
        # This ensures no sample is used to tune the rule for itself.
        base_estimator_for_cv = clone(self.estimator)
        
        # Use StratifiedKFold for balanced OOF predictions
        skf = StratifiedKFold(n_splits=self.n_folds, shuffle=True, random_state=self.random_state)
        
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                oof_proba = cross_val_predict(
                    base_estimator_for_cv, 
                    X, 
                    y, 
                    cv=skf, 
                    method='predict_proba',
                    n_jobs=-1
                )
            except Exception as e:
                # Fallback if cross_val_predict fails (e.g. due to sparse matrix issues or small classes)
                # In this case, we will just use simple argmax (identity rule) and fit the base model.
                # This is a safe fallback to ensure the code doesn't crash.
                raise e

        # 2. Tune the decision rule using OOF predictions
        # We use a simple Logistic Regression as a meta-classifier on the probabilities.
        # This learns a linear combination of log-probabilities (with an intercept) which is
        # equivalent to adjusting class priors/weights, a robust and standard technique
        # to correct for class imbalance or bias in the base classifier's probability calibration.
        
        # Ensure classes are sorted for consistency
        classes = np.sort(np.unique(y))
        
        meta_clf = LogisticRegression(
            max_iter=1000, 
            random_state=self.random_state,
            solver='lbfgs',
            multi_class='auto' # Let sklearn decide (OvR for >2 classes usually best for small n_classes)
        )
        
        # The meta-clf learns: P(correct_class | base_proba)
        # It effectively maps the base classifier's probability space to the true label space.
        meta_clf.fit(oof_proba, y)
        self.meta_clf_ = meta_clf

        # 3. Fit the base estimator on ALL training data (final model)
        # We clone the original unfitted estimator to avoid state leakage from the CV step.
        self.base_estimator_ = clone(self.estimator)
        self.base_estimator_.fit(X, y)
        
        return self

    def predict_proba(self, X):
        # Get probabilities from the fully fitted base estimator
        base_proba = self.base_estimator_.predict_proba(X)
        # Apply the tuned meta-rule
        return self.meta_clf_.predict_proba(base_proba)

    def predict(self, X):
        probas = self.predict_proba(X)
        classes = self.meta_clf_.classes_
        return classes[np.argmax(probas, axis=1)]

    def get_params(self, deep=True):
        return {"estimator": self.estimator, "n_folds": self.n_folds, "random_state": self.random_state}

    def set_params(self, **params):
        for key, value in params.items():
            setattr(self, key, value)
        return self
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer

# The preprocessor and column lists are assumed to be defined in the previous section.
# We define the pipeline here as required.
clf_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(
        n_estimators=200, 
        max_depth=None, 
        min_samples_split=5, 
        min_samples_leaf=2, 
        n_jobs=-1, 
        random_state=42,
        class_weight='balanced'
    ))
])

model = Wrapper(estimator=clf_pipeline, n_folds=3, random_state=42)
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