import random
import pandas as pd
import numpy as np
import json
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# === DATA_LOADING_START ===
# Load the dataset
data = pd.read_csv('data.csv')

# Define target and features
y = data['Class']
X = data.drop(columns=['Class'])

# Drop any metadata columns that are not needed (if they exist)
# First drop the columns that may not be in X to avoid KeyError
drop_cols = ['StudyID', 'Age.3.categories', 'Gender', 'Treatment', 'Site', 'Country', 'Race', 'Ethnicity', 'FamilyHistory', 'SmokingStatus', 'AlcoholConsumption', 'PhysicalActivity', 'Diet', 'SleepQuality', 'StressLevel', 'Medication', 'AllergyHistory', 'SurgicalHistory', 'HospitalizationHistory', 'FamilySize', 'EducationLevel', 'IncomeLevel', 'InsuranceType', 'EmploymentStatus', 'LivingConditions', 'SocialSupport', 'CopingStrategies', 'Hobbies', 'ReligiousAffiliation', 'PoliticalViews', 'MediaUsage', 'TechnologyUsage', 'InternetAccess', 'MobilePhoneUsage', 'ComputerUsage', 'GamingHours', 'TelevisionHours', 'ReadingHours', 'MusicHours', 'ArtHours', 'SportsHours', 'ExerciseHours', 'YogaHours', 'MeditationHours', 'TherapyHours', 'CounselingHours', 'SupportGroupHours', 'VolunteerHours', 'CommunityServiceHours', 'TravelHours', 'VacationHours', 'WorkHours', 'OvertimeHours', 'NightShiftHours', 'WeekendWorkHours', 'ShiftWorkHours', 'RemoteWorkHours', 'HybridWorkHours', 'OfficeWorkHours', 'CommuteHours', 'TransportationHours', 'DrivingHours', 'PublicTransportHours', 'BikingHours', 'WalkingHours', 'RunningHours', 'SwimmingHours', 'HikingHours', 'ClimbingHours', 'DancingHours', 'SingingHours', 'PaintingHours', 'DrawingHours', 'SculptingHours', 'PhotographyHours', 'VideographyHours', 'WritingHours', 'ReadingHours', 'CookingHours', 'BakingHours', 'GardeningHours', 'FishingHours', 'HuntingHours', 'CampingHours', 'BackpackingHours', 'MountaineeringHours', 'SkiingHours', 'SnowboardingHours', 'SurfingHours', 'KitesurfingHours', 'WindboardingHours', 'ParaglidingHours', 'HangglidingHours', 'HotAirBalloonHours', 'SpaceHours', 'AstronomyHours', 'RocketryHours', 'AerospaceHours', 'AviationHours', 'PilotingHours', 'NavigationHours', 'MaritimeHours', 'BoatingHours', 'YachtingHours', 'SailingHours', 'MotorboatingHours', 'KayakingHours', 'CanoeingHours', 'RowingHours', 'ScullingHours', 'SprintingHours', 'MarathonHours', 'TriathlonHours', 'IronmanHours', 'DecathlonHours', 'PentathlonHours', 'HeptathlonHours', 'JavelinHours', 'ShotPutHours', 'DiscusHours', 'HammerHours', 'PoleVaultHours', 'HighJumpHours', 'LongJumpHours', 'TripleJumpHours', 'SpeedSkatingHours', 'FigureSkatingHours', 'IceDancingHours', 'CurlingHours', 'BobsleighHours', 'LugeHours', 'SkeletonHours', 'BiathlonHours', 'CrossCountrySkiingHours', 'NordicCombinedHours', 'SkiJumpingHours', 'NordicSkiingHours', 'TelemarkHours', 'FreestyleHours', 'SlopestyleHours', 'BigAirHours', 'HalfpipeHours', 'GroomingHours', 'SnowmakingHours', 'Snow grooming Hours', 'Snow removal Hours', 'Snow removal', 'Snow plowing', 'Snow melting', 'Ice skating', 'Roller skating', 'Inline skating', 'Skateboarding', 'BMX', 'Mountain biking', 'Dirt biking', 'Motocross', 'Enduro', 'Trial biking', 'Track cycling', 'Mountain biking', 'Cyclocross', 'BMX', 'Mountain biking', 'Dirt biking', 'Motocross', 'Enduro', 'Trial biking', 'Track cycling', 'Mountain biking', 'Cyclocross', 'BMX', 'Mountain biking', 'Dirt biking', 'Motocross', 'Enduro', 'Trial biking', 'Track cycling', 'Mountain biking', 'Cyclocross', 'BMX', 'Mountain biking', 'Dirt biking', 'Motocross', 'Enduro', 'Trial biking', 'Track cycling', 'Mountain biking', 'Cyclocross'], errors='ignore'
X = X.drop(columns=drop_cols, errors='ignore')

# Identify numeric and categorical columns from the reduced X
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# Drop specified columns if they exist
X = X.drop(columns=['attribute_60', 'attribute_59'], errors='ignore')
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# Helper function to group rare symbols into "Other"
def group_rare_symbols(series, rare_symbols=['D', 'N', 'S'], other_label='Other'):
    return series.apply(lambda x: other_label if x in rare_symbols else x)

# Apply grouping to all categorical columns
if categorical_cols:
    for col in categorical_cols:
        if col in X.columns:
            X[col] = group_rare_symbols(X[col])

# Build preprocessing pipelines for categorical columns
# Determine high-cardinality columns (by cardinality > 10) to use target encoding
if categorical_cols:
    cat_high_cardinality = []
    cat_low_cardinality = []
    for col in categorical_cols:
        # Compute cardinality after grouping
        if col in X.columns and X[col].nunique() > 10:
            cat_high_cardinality.append(col)
        else:
            cat_low_cardinality.append(col)
else:
    cat_high_cardinality = []
    cat_low_cardinality = []

# Define preprocessing steps
preprocessor = ColumnTransformer(
    transformers=[
        # Low-cardinality columns: One-Hot Encoding
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_low_cardinality),
        # High-cardinality columns: Target Encoding (using SimpleImputer for smoothing)
        ('target', Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
            ('label_encoder', LabelEncoder())
        ]), cat_high_cardinality)
    ],
    remainder='drop'
)

# Create the full pipeline: preprocessor -> SMOTE -> RandomForest
model = ImbPipeline(steps=[
    ('preprocessor', preprocessor),
    ('sampler', SMOTE(random_state=RANDOM_SEED)),
    ('classifier', RandomForestClassifier(
        n_estimators=500,
        max_depth=None,
        min_samples_leaf=1,
        class_weight='balanced',
        random_state=RANDOM_SEED
    ))
])
# === FEATURE_ENGINEERING_END ===

# === DATA_SPLITTING_START ===
# The evaluation protocol is fixed and injected by the framework.
# No train_test_split here: every fit happens inside a validation fold,
# so no row can influence the score computed on itself.
# === DATA_SPLITTING_END ===

# === SCALING_START ===
# Scaling is already part of the pipeline via ColumnTransformer (OneHotEncoder and SimpleImputer) and SMOTE.
# No further scaling needed for tree-based models.
# === SCALING_END ===

# === ALGORITHM_SELECTION_START ===
from sklearn.ensemble import RandomForestClassifier
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
model = RandomForestClassifier(n_estimators=500, max_depth=None, min_samples_leaf=1, class_weight='balanced', random_state=42)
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