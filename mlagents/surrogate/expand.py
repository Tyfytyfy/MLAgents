"""Rozszerzanie przestrzeni poszukiwan: stala lista albo propozycje modelu jezykowego.

Po co dwa warianty. Jesli LLM proponuje "dolóz XGBoost i CatBoost", to jest decyzja —
ale STALA LISTA zaproponowalaby to samo, dla kazdego zbioru, za darmo. Uczciwe porownanie
nie brzmi wiec "rdzen vs rdzen + LLM", tylko:

    rdzen + rozszerzenia OD LLM (dobrane pod zbior)
    rdzen + rozszerzenia STALE (te same wszedzie)

Roznica miedzy tymi dwoma to cala wartosc modelu jezykowego jako proponenta. Bez ramienia
ze stala lista nie da sie jej odroznic od "wieksza przestrzen pomaga".

Rdzen jest chroniony: `build_space` przyjmuje rozszerzenia, ale nie pozwala usunac zadnej
wartosci rdzeniowej. Zmierzone uzasadnienie: heurystyczna rekomendacja pominela na
`mfeat-morphological` model, ktory jest tam najlepszy.
"""

import importlib
import json
import time

from mlagents.surrogate.space import FIELDS

# Stala lista — kontrola. Tylko pakiety faktycznie zainstalowane w srodowisku.
FIXED_EXTENSIONS = {
    "model": [
        "xgboost.XGBClassifier",
        "lightgbm.LGBMClassifier",
        "catboost.CatBoostClassifier",
        "sklearn.neural_network.MLPClassifier",
        "sklearn.naive_bayes.GaussianNB",
    ],
    "scaler": [
        "sklearn.preprocessing.QuantileTransformer",
        "sklearn.preprocessing.MaxAbsScaler",
    ],
    "selector": [
        "sklearn.feature_selection.SelectFromModel",
    ],
    "sampler": [
        "imblearn.over_sampling.BorderlineSMOTE",
        "imblearn.combine.SMOTETomek",
    ],
}

MAX_PER_FIELD = 5

# Moduly przeszukiwane, gdy model zwroci sama nazwe klasy zamiast pelnej sciezki.
# Zmierzone na qwen3.5:4b: cztery poprawne propozycje (SelectPercentile, ADASYN,
# SMOTEENN) zostaly odrzucone tylko dlatego, ze przyszly bez modulu. Wymaganie
# dokladnej sciezki od modelu 4B jest nierealistyczne — latwiej ja odtworzyc.
SEARCH_MODULES = (
    "sklearn.preprocessing", "sklearn.feature_selection", "sklearn.decomposition",
    "sklearn.ensemble", "sklearn.linear_model", "sklearn.svm", "sklearn.neighbors",
    "sklearn.naive_bayes", "sklearn.neural_network", "sklearn.tree",
    "imblearn.over_sampling", "imblearn.under_sampling", "imblearn.combine",
    "xgboost", "lightgbm", "catboost",
)


def resolve(name: str) -> str | None:
    """Pelna sciezka importu dla nazwy klasy. Zwraca None, gdy klasy nie ma nigdzie."""
    if not isinstance(name, str) or not name.strip():
        return None
    name = name.strip()
    if "." in name:
        return name if importable(name) else None
    for module in SEARCH_MODULES:
        if importable(f"{module}.{name}"):
            return f"{module}.{name}"
    return None


def importable(path: str) -> bool:
    """Czy sciezke da sie zaimportowac. Propozycja modelu jezykowego moze wskazywac
    pakiet, ktorego nie ma — wtedy caly przebieg padlby na pierwszej ewaluacji."""
    from mlagents.components.registry import get as get_component, is_component
    if is_component(path):
        return get_component(path) is not None
    if not isinstance(path, str) or "." not in path:
        return False
    module, _, cls = path.rpartition(".")
    try:
        return hasattr(importlib.import_module(module), cls)
    except Exception:
        return False


def validate_extensions(proposed: dict) -> tuple[dict, list[str]]:
    """(rozszerzenia_wykonalne, odrzucone_z_powodem)."""
    ok, rejected = {}, []
    for field, paths in (proposed or {}).items():
        if field not in FIELDS:
            rejected.append(f"{field}: nieznane pole")
            continue
        keep = []
        for p in (paths or []):
            if len(keep) >= MAX_PER_FIELD and not str(p).startswith("component:"):
                continue
            pelna = p if importable(p) and str(p).startswith("component:") else resolve(p)
            if pelna:
                keep.append(pelna)
            else:
                rejected.append(f"{p}: nie znaleziono takiej klasy")
        if keep:
            ok[field] = keep
    return ok, rejected


PROMPT = """You are extending the search space of an AutoML system for THIS dataset.

The system already searches a fixed core of components:
  scaler   : none, StandardScaler, MinMaxScaler, RobustScaler, PowerTransformer
  selector : none, VarianceThreshold, SelectKBest, PCA
  sampler  : none, SMOTE, RandomUnderSampler, class_weight
  model    : LogisticRegression, SVC, KNeighbors, RandomForest, ExtraTrees, HistGradientBoosting

{measurements}

Propose ADDITIONAL components that are promising FOR THIS DATASET specifically, and that
the core does not already contain. Justify each by the measurements above, not by general
reputation - a component that is merely popular adds nothing here.

Rules:
- Full import paths only, e.g. "xgboost.XGBClassifier".
- At most {max_per_field} per field. Fewer is better; propose nothing for a field where
  the measurements give no reason.
- Only packages that are certainly installed: sklearn, xgboost, lightgbm, catboost, imblearn.
- You cannot remove anything from the core, only add.

Return ONLY JSON:
{{"model": [...], "scaler": [...], "selector": [...], "sampler": [...],
  "reasoning": "one sentence per proposed component, referring to the measurements"}}
"""


def build_prompt(state) -> str:
    parts = []
    da = state.get("data_analysis") or {}
    if da.get("profile"):
        parts.append(f"Dataset profile: {da['profile']}")
    if da.get("linearity"):
        parts.append(f"Linearity: {da['linearity']}")
    if da.get("signal"):
        parts.append(f"Signal: {da['signal']}")

    rel = (state.get("feature_relations") or {}).get("linear_signal") or {}
    if rel.get("nonlinear_gain") is not None:
        parts.append(f"Measured non-linearity gain: {rel['nonlinear_gain']:+.4f} accuracy "
                     f"(linear {rel['linear']:.4f}, flexible {rel['nonlinear']:.4f})")

    fr = state.get("feature_relations") or {}
    if fr.get("n_features"):
        parts.append(f"Features: {fr['n_features']}, of which "
                     f"{len(fr.get('zero_information', []))} carry no information, "
                     f"{len(fr.get('redundant_pairs', []))} redundant pairs")

    probe = state.get("portfolio_results") or []
    if probe:
        ranked = "\n".join(f"  {r['model']}: {r['accuracy']:.4f}" for r in probe[:6])
        parts.append(f"Measured baseline pipelines on this dataset:\n{ranked}")

    return PROMPT.format(measurements="\n".join(parts) or "(no measurements available)",
                         max_per_field=MAX_PER_FIELD)


def expand_space_node(state) -> dict:
    """Rozszerza przestrzen. Tryb `fixed` nie wywoluje modelu jezykowego."""
    mode = state.get("expansion_mode", "off")
    if mode == "off":
        return {"space_extensions": {}}

    if mode == "fixed":
        ok, rejected = validate_extensions(FIXED_EXTENSIONS)
        print(f"=== PRZESTRZEN: stala lista, {sum(len(v) for v in ok.values())} komponentow ===")
        if rejected:
            print(f"    odrzucone (brak pakietu): {len(rejected)}")
        return {"space_extensions": ok}

    if mode == "components":
        # stala lista + wszystko, co jest w rejestrze komponentow (zdefiniowane recznie
        # albo przez LLM narzedziem define_component); bez wywolania modelu jezykowego
        from mlagents.components.registry import by_field
        proposed = {f: list(v) for f, v in FIXED_EXTENSIONS.items()}
        for field, paths in by_field().items():
            proposed.setdefault(field, []).extend(paths)
        ok, rejected = validate_extensions(proposed)
        n_comp = sum(1 for v in ok.values() for p in v if p.startswith("component:"))
        print(f"=== PRZESTRZEN: stala lista + {n_comp} zarejestrowanych komponentow ===")
        for field, paths in ok.items():
            comps = [p.split(":", 1)[1] for p in paths if p.startswith("component:")]
            if comps:
                print(f"    {field:9} + {', '.join(comps)}")
        return {"space_extensions": ok}

    from langchain_core.messages import HumanMessage
    from mlagents.llm import get_llm, describe

    started = time.time()
    print(f"=== PRZESTRZEN: propozycje od {describe('expand_space')} ===")
    try:
        raw = get_llm("expand_space").invoke([HumanMessage(content=build_prompt(state))]).content
        text = raw.split("```json")[1].split("```")[0] if "```json" in raw else raw
        text = text[text.find("{"):text.rfind("}") + 1]
        proposed = json.loads(text)
    except Exception as exc:
        print(f"    propozycje pominiete: {type(exc).__name__}: {exc}")
        return {"space_extensions": {}}

    reasoning = proposed.pop("reasoning", "")
    ok, rejected = validate_extensions(proposed)
    for field, paths in ok.items():
        print(f"    {field:9} + {', '.join(p.rsplit('.', 1)[-1] for p in paths)}")
    for r in rejected:
        print(f"    ODRZUCONE {r}")
    if reasoning:
        print(f"    uzasadnienie: {str(reasoning)[:220]}")
    print(f"    ({time.time() - started:.1f}s)")
    return {"space_extensions": ok, "expansion_reasoning": reasoning,
            "expansion_rejected": rejected}
