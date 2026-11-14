"""Kanoniczny protokół ewaluacji wstrzykiwany do każdego wygenerowanego skryptu.

Motywacja: w przebiegu 20260828_212631 tylko 36% ze 116 wygenerowanych plików raportowało
liczbę nieobciążoną. Pozostałe albo wykonywały walidację krzyżową po pełnym zbiorze po
wcześniejszym podziale (30%), albo raportowały wynik z tych samych danych, na których
dobrano hiperparametry (33%). W jednym przebiegu współistniały trzy protokoły, a pętla
poprawy liczyła nagrody z różnic między nimi.

Dokładanie kolejnych reguł do promptu nie rozwiązuje problemu, bo każdy przebieg ujawnia
nowy wariant tej samej usterki. Zamiast wykrywać błędy po fakcie, ten moduł czyni je
niewyrażalnymi: model musi zostać dostarczony jako NIEWYTRENOWANY obiekt, a cały protokół
walidacji jest renderowany deterministycznie i identycznie w każdej iteracji.

Kontrakt z generatorem kodu:
  - sekcja FEATURE_ENGINEERING wytwarza `X` (DataFrame) i `y`
  - sekcje SCALING / ALGORITHM_SELECTION / HYPERPARAMETERS wytwarzają `model` —
    niewytrenowany estymator albo Pipeline zawierający CAŁE przetwarzanie wstępne
  - sekcje DATA_SPLITTING, MODEL_TRAINING i PREDICTION są nadpisywane przez ten moduł
"""

import re

N_SPLITS = 10
RANDOM_SEED = 42

# Protokol 6:2:2 - zbior testowy odlozony raz, dotykany raz. Uzywany w plan_porownania.md,
# zeby porownanie z SELA i z Agentic Search Spaces szlo po tym samym podziale co u nich.
#
# Uwaga projektowa: sam pojedynczy podzial dev odebralby nam wektory foldow, a na nich opiera
# sie nagroda sparowana (docs/czytaj/08_teoria.md §2: wariancja 2 sigma^2 (1-rho)/n zamiast 2 sigma^2/n).
# Dlatego wewnatrz czesci train+dev (80%) nadal dziala walidacja krzyzowa: daje sygnal do
# WYBORU i wektory foldow, a zbior testowy zostaje nietkniety do konca przebiegu. Jest to
# bogatsza procedura selekcji niz jednorazowy dev i tak trzeba to raportowac - nie ukrywac.
TEST_FRACTION = 0.2
N_SPLITS_INNER = 4          # 4 foldy po 80% zbioru = po 20% calosci, czyli skala jak dev
PROTOCOL_CV10 = "cv10"
PROTOCOL_622 = "holdout622"
TEST_LINE_PREFIX = "TEST_JSON:"


def hide_test(metrics):
    """Metryki bez wyniku na zbiorze testowym - do wszystkiego, co widzi model jezykowy.

    Wynik testowy jest liczony przy kazdym wykonaniu, ale czyta go tylko analiza po przebiegu
    (run_controller_study.summarize). Gdyby trafil do promptu, wykonawca moglby kierowac
    zmiany pod test i protokol 6:2:2 stracilby sens.
    """
    if not isinstance(metrics, dict):
        return metrics
    return {k: v for k, v in metrics.items() if k != "test"}


def strip_test_lines(logs: str) -> str:
    """Logi wykonania bez linii TEST_JSON (z tego samego powodu co hide_test)."""
    if not logs or TEST_LINE_PREFIX not in logs:
        return logs
    return "\n".join(l for l in logs.splitlines() if not l.lstrip().startswith(TEST_LINE_PREFIX))

# Sekcje odbierane generatorowi — ich treść jest zawsze zastępowana.
MANAGED_SECTIONS = ("DATA_SPLITTING", "MODEL_TRAINING", "PREDICTION")

DATA_SPLITTING_BODY = """# The evaluation protocol is fixed and injected by the framework.
# No train_test_split here: every fit happens inside a validation fold,
# so no row can influence the score computed on itself.
"""

MODEL_TRAINING_BODY = """# Training happens inside each fold of the fixed protocol below.
"""

CANONICAL_PROTOCOL_MARKER = "FIXED EVALUATION PROTOCOL"

PREDICTION_BODY = """# --- FIXED EVALUATION PROTOCOL - generated, not written by the model ---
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

# Etykiety tekstowe kodujemy raz, tutaj. XGBoost i LightGBM odrzucaja 'bus'/'van'
# (qwen na vehicle, 31.10.2026), a model jezykowy nie zawsze o tym pamieta. Nazwy
# klas wracaja w diagnostyce przez _lab, wiec prompt dalej widzi 'saab', nie '2'.
_le = None
if not _pd.api.types.is_numeric_dtype(_pd.Series(_np.asarray(y))):
    from sklearn.preprocessing import LabelEncoder as _LabelEncoder
    _le = _LabelEncoder().fit(_np.asarray(y).astype(str))
    y = _pd.Series(_le.transform(_np.asarray(y).astype(str)), index=getattr(y, "index", None))
_lab = (lambda _v: str(_le.classes_[int(_v)])) if _le is not None else str

_cv = _StratifiedKFold(n_splits={n_splits}, shuffle=True, random_state={seed})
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
    print(f"Fold {{_fold}} Accuracy: {{_acc}}")
    print(f"Fold {{_fold}} Precision: {{_prec}}")
    print(f"Fold {{_fold}} Recall: {{_rec}}")
    print(f"Fold {{_fold}} F1 Score: {{_f1}}")
    print(f"Fold {{_fold}} ROC AUC: {{_auc}}")

_means = _np.array(_fold_scores).mean(axis=0)
print(f"Accuracy: {{_means[0]}}")
print(f"Precision: {{_means[1]}}")
print(f"Recall: {{_means[2]}}")
print(f"F1 Score: {{_means[3]}}")
print(f"ROC AUC: {{_means[4]}}")
print(f"Fold std: {{_np.array(_fold_scores)[:, 0].std()}}")

# Diagnostyka per klasa. Srednia wazona nie mowi, KTORE klasy zawodza - przy dziesieciu
# klasach "0,72" nie niesie zadnej wskazowki, a "klasa 2: recall 0,38, mylona z 3"
# wskazuje, co poprawiac. Format JSON, zeby generyczny parser metryk go nie przechwycil.
_all_true = _np.concatenate(_true_parts)
_all_pred = _np.concatenate(_pred_parts)
_labels = sorted(set(_all_true.tolist()))
_rec_pc = _recall_score(_all_true, _all_pred, labels=_labels, average=None, zero_division=0)
print("PER_CLASS_JSON: " + _json.dumps({{
    "recall": {{_lab(_l): round(float(_r), 4) for _l, _r in zip(_labels, _rec_pc)}},
    "support": {{_lab(_l): int((_all_true == _l).sum()) for _l in _labels}},
}}))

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
    _oof = _pd.DataFrame({{"row": _np.concatenate(_idx_parts),
                          "y_true": _all_true if _le is None else _le.classes_[_all_true.astype(int)],
                          "y_pred": _all_pred if _le is None else _le.classes_[_all_pred.astype(int)]}}).sort_values("row")
    _oof.to_csv("oof_predictions.csv", index=False)
except Exception as _exc:
    print(f"OOF not saved: {{_exc}}")
"""


TEST_HOLDOUT_BODY = """# --- FIXED EVALUATION PROTOCOL 6:2:2 - generated, not written by the model ---
# Zbior testowy (20%) odlozony PRZED czymkolwiek i dotykany RAZ, na samym koncu.
# Sygnal do wyboru pochodzi z walidacji krzyzowej po pozostalych 80% - stad wektory foldow,
# ktorych potrzebuje nagroda sparowana. `model` musi byc NIEWYTRENOWANY.
from sklearn.base import clone as _clone
from sklearn.model_selection import StratifiedKFold as _StratifiedKFold
from sklearn.model_selection import train_test_split as _tts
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

# Etykiety tekstowe kodujemy raz, tutaj. XGBoost i LightGBM odrzucaja 'bus'/'van'
# (qwen na vehicle, 31.10.2026), a model jezykowy nie zawsze o tym pamieta. Nazwy
# klas wracaja w diagnostyce przez _lab, wiec prompt dalej widzi 'saab', nie '2'.
_le = None
if not _pd.api.types.is_numeric_dtype(_pd.Series(_np.asarray(y))):
    from sklearn.preprocessing import LabelEncoder as _LabelEncoder
    _le = _LabelEncoder().fit(_np.asarray(y).astype(str))
    y = _pd.Series(_le.transform(_np.asarray(y).astype(str)), index=getattr(y, "index", None))
_lab = (lambda _v: str(_le.classes_[int(_v)])) if _le is not None else str

_X_all, _y_all = X, y
_idx_all = _np.arange(len(_y_all))
_idx_sel, _idx_test = _tts(_idx_all, test_size={test_fraction}, random_state={split_seed},
                           stratify=_np.asarray(_y_all))
_take = lambda _D, _i: (_D.iloc[_i] if hasattr(_D, "iloc") else _D[_i])
_X_sel, _y_sel = _take(_X_all, _idx_sel), _take(_y_all, _idx_sel)
_X_test, _y_test = _take(_X_all, _idx_test), _take(_y_all, _idx_test)
print(f"PROTOCOL 6:2:2 - wybor na {{len(_idx_sel)}} wierszach, test odlozony {{len(_idx_test)}}")

_cv = _StratifiedKFold(n_splits={n_splits}, shuffle=True, random_state={seed})
_fold_scores = []
_true_parts, _pred_parts, _idx_parts = [], [], []

for _fold, (_tr, _te) in enumerate(_cv.split(_X_sel, _y_sel), 1):
    _X_tr, _X_te = _take(_X_sel, _tr), _take(_X_sel, _te)
    _y_tr, _y_te = _take(_y_sel, _tr), _take(_y_sel, _te)

    _est = _clone(model)
    _est.fit(_X_tr, _y_tr)
    _pred = _est.predict(_X_te)

    _acc = _accuracy_score(_y_te, _pred)
    _prec = _precision_score(_y_te, _pred, average="weighted", zero_division=0)
    _rec = _recall_score(_y_te, _pred, average="weighted", zero_division=0)
    _f1 = _f1_score(_y_te, _pred, average="weighted", zero_division=0)
    try:
        _proba = _est.predict_proba(_X_te)
        _auc = (_roc_auc_score(_y_te, _proba[:, 1]) if _proba.shape[1] == 2
                else _roc_auc_score(_y_te, _proba, multi_class="ovr", average="weighted"))
    except Exception:
        _auc = 0.0

    _fold_scores.append((_acc, _prec, _rec, _f1, _auc))
    _true_parts.append(_np.asarray(_y_te))
    _pred_parts.append(_np.asarray(_pred))
    _idx_parts.append(_np.asarray(_idx_sel)[_te])
    print(f"Fold {{_fold}} Accuracy: {{_acc}}")
    print(f"Fold {{_fold}} Precision: {{_prec}}")
    print(f"Fold {{_fold}} Recall: {{_rec}}")
    print(f"Fold {{_fold}} F1 Score: {{_f1}}")
    print(f"Fold {{_fold}} ROC AUC: {{_auc}}")

_means = _np.array(_fold_scores).mean(axis=0)
print(f"Accuracy: {{_means[0]}}")
print(f"Precision: {{_means[1]}}")
print(f"Recall: {{_means[2]}}")
print(f"F1 Score: {{_means[3]}}")
print(f"ROC AUC: {{_means[4]}}")
print(f"Fold std: {{_np.array(_fold_scores)[:, 0].std()}}")

_all_true = _np.concatenate(_true_parts)
_all_pred = _np.concatenate(_pred_parts)
_labels = sorted(set(_all_true.tolist()))
_rec_pc = _recall_score(_all_true, _all_pred, labels=_labels, average=None, zero_division=0)
print("PER_CLASS_JSON: " + _json.dumps({{
    "recall": {{_lab(_l): round(float(_r), 4) for _l, _r in zip(_labels, _rec_pc)}},
    "support": {{_lab(_l): int((_all_true == _l).sum()) for _l in _labels}},
}}))
_cm = _confusion_matrix(_all_true, _all_pred, labels=_labels)
_conf = [[_lab(_a), _lab(_b), int(_cm[_i][_j])]
         for _i, _a in enumerate(_labels) for _j, _b in enumerate(_labels)
         if _i != _j and _cm[_i][_j] > 0]
_conf.sort(key=lambda _r: -_r[2])
print("CONFUSION_JSON: " + _json.dumps(_conf[:5]))
try:
    _oof = _pd.DataFrame({{"row": _np.concatenate(_idx_parts),
                          "y_true": _all_true if _le is None else _le.classes_[_all_true.astype(int)],
                          "y_pred": _all_pred if _le is None else _le.classes_[_all_pred.astype(int)]}}).sort_values("row")
    _oof.to_csv("oof_predictions.csv", index=False)
except Exception as _exc:
    print(f"OOF not saved: {{_exc}}")

# --- ZBIOR TESTOWY: jedno dopasowanie na calych 80%, jedna ocena. Wypisywany jako JSON,
# zeby parser metryk glownych go NIE przechwycil - petla nie moze optymalizowac pod test.
try:
    _final = _clone(model)
    _final.fit(_X_sel, _y_sel)
    # ravel: niektore modele zwracaja predykcje (n, 1); bez tego DataFrame ponizej wywracal caly wynik testowy
    _tp = _np.asarray(_final.predict(_X_test)).ravel()
    _t_acc = float(_accuracy_score(_y_test, _tp))
    _t_f1w = float(_f1_score(_y_test, _tp, average="weighted", zero_division=0))
    _t_f1b = float(_f1_score(_y_test, _tp, average="binary", zero_division=0)) if len(_labels) == 2 else None
    try:
        _pr = _final.predict_proba(_X_test)
        _t_auc = float(_roc_auc_score(_y_test, _pr[:, 1]) if _pr.shape[1] == 2
                       else _roc_auc_score(_y_test, _pr, multi_class="ovr", average="weighted"))
        # ECE: kalibracja, 10 kubelkow na pewnosci predykcji
        _conf_max = _pr.max(axis=1)
        _ok = (_np.asarray(_tp) == _np.asarray(_y_test)).astype(float)
        _bins = _np.clip((_conf_max * 10).astype(int), 0, 9)
        _ece = float(sum(abs(_ok[_bins == _b].mean() - _conf_max[_bins == _b].mean())
                         * (_bins == _b).sum() / len(_bins)
                         for _b in range(10) if (_bins == _b).sum() > 0))
    except Exception:
        _t_auc, _ece = None, None
    print("TEST_JSON: " + _json.dumps({{"n_test": int(len(_idx_test)), "accuracy": _t_acc,
                                       "f1_weighted": _t_f1w, "f1_binary": _t_f1b,
                                       "roc_auc": _t_auc, "ece": _ece}}))
    try:
        _pd.DataFrame({{"row": _idx_test, "y_true": _np.asarray(_y_test).ravel(),
                       "y_pred": _tp}}).to_csv("test_predictions.csv", index=False)
    except Exception as _exc:
        print(f"test predictions not saved: {{_exc}}")
except Exception as _exc:
    print(f"TEST_JSON: {{_json.dumps({{'error': str(_exc)[:200]}})}}")
"""


# Waznosc cech liczona przez szablon, nie przez model jezykowy. W badaniu Haiku (31.10.2026)
# sekcja pisana przez model padala po policzeniu wyniku: `model.named_steps` na estymatorze,
# ktory nie jest Pipeline'em, `best_estimator_` na SVC - 26 odrzuconych iteracji z poprawnym
# wynikiem. Tu: estymator z ostatniego foldu, bez dodatkowego trenowania, bledy wyciszone.
FEATURE_IMPORTANCE_BODY = """# --- FEATURE IMPORTANCE - generated, not written by the model ---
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
"""


# Strażnik zadania. Z4 steel-plates-fault, eta = 1, ziarno 13 (dok. 19, 14.11.2026): kod lidera
# „brał pierwsze dwie klasy” z siedmiu i usuwał resztę wierszy; selekcja 0,97 i test 1,0 dotyczyły
# innego, łatwiejszego zadania, a bramka tego nie widziała. Przed oceną sprawdzamy więc, że po
# wczytaniu danych kod ma tyle samo wierszy i te same liczności klas co dane wejściowe. Liczności,
# a nie nazwy klas, bo przekodowanie etykiet (LabelEncoder) zadania nie zmienia.
TASK_GUARD_BODY = """# --- STRAZNIK ZADANIA - generated, not written by the model ---
_guard_counts = sorted(_pd.Series(_np.asarray(y)).astype(str).value_counts().tolist())
if len(y) != {n_rows} or _guard_counts != {class_counts}:
    raise RuntimeError(
        "ZMIANA ZADANIA: po wczytaniu danych jest " + str(len(y)) + " wierszy i liczności klas "
        + str(_guard_counts) + ", a dane wejściowe mają {n_rows} wierszy i liczności {class_counts}. "
        "Nie usuwaj, nie podpróbkowuj ani nie dodawaj wierszy (braki uzupełniaj w Pipeline, "
        "resampling tylko wewnątrz Pipeline z imblearn, przy limicie czasu tańszy estymator) "
        "i nie łącz ani nie odrzucaj klas: ocena musi dotyczyć całego zadania.")
# --- KONIEC STRAZNIKA ---
"""
TASK_GUARD_PATTERN = re.compile(r"^# --- STRAZNIK ZADANIA.*?^# --- KONIEC STRAZNIKA ---\n",
                                re.DOTALL | re.MULTILINE)


def strip_task_guard(code: str) -> str:
    """Kod bez strażnika: dla próby na próbce danych, która z definicji ma mniej wierszy."""
    return TASK_GUARD_PATTERN.sub("", code)


def task_guard_from_data(csv_path: str, target: str | None) -> dict | None:
    """Liczba wierszy z etykietą i posortowane liczności klas w danych wejściowych."""
    import pandas as pd
    if not target:
        print("STRAŻNIK ZADANIA WYŁĄCZONY: brak nazwy kolumny celu")
        return None
    try:
        # Etykiety czytamy dosłownie: klasa „NA” albo „None” to klasa, nie brak (recenzja 14.11).
        # Za brak uznajemy tylko pustą komórkę.
        col = pd.read_csv(csv_path, usecols=[target], dtype=str, keep_default_na=False)[target]
    except (ValueError, KeyError, FileNotFoundError) as e:
        print(f"STRAŻNIK ZADANIA WYŁĄCZONY: {type(e).__name__}: {e}")
        return None
    col = col[col.str.strip() != ""]
    return {"n_rows": int(len(col)), "class_counts": sorted(int(c) for c in col.value_counts())}


def _with_guard(body: str, task_guard: dict | None) -> str:
    """Wstawia strażnika zaraz po importach protokołu, przed kodowaniem etykiet."""
    if not task_guard:
        return body
    anchor = "import pandas as _pd\n"
    guard = TASK_GUARD_BODY.format(n_rows=task_guard["n_rows"], class_counts=task_guard["class_counts"])
    return body.replace(anchor, anchor + guard, 1)


def _section_pattern(name: str) -> re.Pattern:
    return re.compile(
        rf"(^[ \t]*#\s*===\s*{name}_START\s*===[ \t]*\n)(.*?)(^[ \t]*#\s*===\s*{name}_END\s*===)",
        re.DOTALL | re.MULTILINE,
    )


def canonical_bodies(n_splits: int = N_SPLITS, seed: int = RANDOM_SEED,
                    protocol: str = PROTOCOL_CV10, split_seed: int = RANDOM_SEED,
                    task_guard: dict | None = None) -> dict[str, str]:
    if protocol == PROTOCOL_622:
        pred = TEST_HOLDOUT_BODY.format(n_splits=N_SPLITS_INNER, seed=seed,
                                        test_fraction=TEST_FRACTION, split_seed=split_seed)
    else:
        pred = PREDICTION_BODY.format(n_splits=n_splits, seed=seed)
    pred = _with_guard(pred, task_guard)
    return {
        "DATA_SPLITTING": DATA_SPLITTING_BODY,
        "MODEL_TRAINING": MODEL_TRAINING_BODY,
        "PREDICTION": pred,
        "FEATURE_IMPORTANCE": FEATURE_IMPORTANCE_BODY,
    }


def enforce_evaluation_protocol(code: str, n_splits: int = N_SPLITS,
                                seed: int = RANDOM_SEED, protocol: str = PROTOCOL_CV10,
                                split_seed: int = RANDOM_SEED,
                                task_guard: dict | None = None) -> tuple[str, list[str]]:
    """Zastępuje sekcje ewaluacyjne treścią kanoniczną.

    Zwraca (kod_po_podmianie, lista_podmienionych_sekcji). Sekcje nieobecne w kodzie
    są zgłaszane jako brakujące przez `missing_sections`.
    """
    replaced = []
    for name, body in canonical_bodies(n_splits, seed, protocol, split_seed, task_guard).items():
        pattern = _section_pattern(name)
        if not pattern.search(code):
            continue
        code = pattern.sub(lambda m: m.group(1) + body + m.group(3), code, count=1)
        replaced.append(name)
    return code, replaced


def missing_sections(code: str) -> list[str]:
    return [n for n in MANAGED_SECTIONS if not _section_pattern(n).search(code)]


def model_variable_defined(code: str) -> bool:
    """Czy kod definiuje `model` — obiekt, który protokół sklonuje i wytrenuje."""
    return bool(re.search(r"^\s*model\s*=(?!=)", code, re.MULTILINE))
