"""Miary relacyjne: zależności cecha-cel i cecha-cecha.

Wszystkie statystyki, które system dotąd podawał `data_agent`, są BRZEGOWE — opisują
każdą kolumnę osobno (typ, braki, kwantyle, wartości odstające). Model językowy nie
policzy z nich tego, co decyduje o wyborze algorytmu: która cecha w ogóle niesie sygnał,
które cechy się dublują i czy zależność jest liniowa.

Skutek tej luki jest zmierzony. Na `mfeat-morphological` `target_agent` zalecił
SVC / KNeighbors / GradientBoosting z heurystyki "HIGH DIMENSIONAL -> RandomForest",
podczas gdy najlepsza na tym zbiorze jest `LogisticRegression` (0,7440 wobec 0,7190).
Nikt nie zmierzył, że sygnał jest tam liniowy.

Miary działają na kolumnach bez nazw. Informacja wzajemna nie potrzebuje wiedzieć,
czym jest `V17` — wystarczy, że mierzy, ile `V17` mówi o celu.

Wszystko liczone na podpróbce, deterministycznie, bez wywołań API.
"""

import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

MAX_ROWS = 2000
N_SPLITS = 3
RANDOM_SEED = 42
REDUNDANCY_THRESHOLD = 0.95
ZERO_INFO_THRESHOLD = 0.01


def guess_target(columns: list[str], objective: str | None) -> str:
    """Deterministyczne zgadnięcie kolumny celu: nazwa wymieniona w treści zadania,
    w razie niepowodzenia ostatnia kolumna. Zgadnięcie jest oznaczane w raporcie,
    a `target_agent` może je nadpisać."""
    if objective:
        low = objective.lower()
        named = [c for c in columns if c.lower() in low]
        if named:
            return max(named, key=len)
    return columns[-1]


def _prepare(df: pd.DataFrame, target: str):
    from sklearn.preprocessing import LabelEncoder
    df = df.dropna(subset=[target])
    if len(df) > MAX_ROWS:
        df = df.sample(MAX_ROWS, random_state=RANDOM_SEED)
    X, y = df.drop(columns=[target]), df[target]
    for c in X.select_dtypes(include=["object", "category", "bool"]).columns:
        X[c] = LabelEncoder().fit_transform(X[c].astype(str))
    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median(numeric_only=True)).fillna(0)
    if y.dtype == "object" or str(y.dtype) == "category":
        y = pd.Series(LabelEncoder().fit_transform(y.astype(str)), index=y.index)
    return X, y


def linear_signal_share(X: pd.DataFrame, y: pd.Series) -> dict:
    """Ile daje model elastyczny ponad liniowy — w punktach accuracy.

        zysk = nieliniowy - liniowy

    Miara jest RÓŻNICĄ, nie ilorazem. Pierwsza wersja normalizowała przez zapas nad klasą
    większościową i szeregowała zbiory błędnie: `steel-plates-fault` wychodził bardziej
    liniowy (0,84) niż `cmc` (0,74), mimo że na `steel` boosting bije regresję logistyczną
    o 8,7 pp, a na `cmc` SVC o 3,3 pp. Dzielenie przez zapas gubi skalę — te same 3 i 7
    punktów procentowych po normalizacji wyglądają podobnie.

    Różnica bezwzględna szereguje poprawnie wszystkie trzy zbiory:
    `mfeat` -0,021 (liniowy wygrywa), `cmc` +0,031, `steel` +0,072.

    Odniesienie nieliniowe to MAKSIMUM z lasu losowego i boostingu, nie sam las. Pierwsza
    wersja używała samego lasu i zawyżała udział na `steel-plates-fault` (0,87 przy
    faktycznie silnie nieliniowej zależności), bo las osiąga tam 0,7682, a boosting 0,8068.
    Zaniżone odniesienie zawyża udział sygnału liniowego.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    counts = y.value_counts()
    keep = y.map(counts) >= N_SPLITS
    X, y = X[keep.values], y[keep.values]
    if y.nunique() < 2 or len(y) < N_SPLITS * 2:
        return {"linear": None, "nonlinear": None, "baseline": None, "share": None}

    baseline = float(y.value_counts(normalize=True).max())
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_SEED)

    def score(model):
        pipe = Pipeline([("scaler", StandardScaler()), ("classifier", model)])
        try:
            return float(np.mean(cross_val_score(pipe, X, y, cv=cv, scoring="accuracy", n_jobs=-1)))
        except Exception:
            return float("nan")

    linear = score(LogisticRegression(max_iter=1000, random_state=RANDOM_SEED))
    candidates = [score(RandomForestClassifier(n_estimators=100, random_state=RANDOM_SEED, n_jobs=-1)),
                  score(HistGradientBoostingClassifier(random_state=RANDOM_SEED))]
    nonlinear = float(np.nanmax(candidates))

    return {"linear": linear, "nonlinear": nonlinear, "baseline": baseline,
            "nonlinear_gain": float(nonlinear - linear)}


def per_feature(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    from sklearn.feature_selection import mutual_info_classif
    mi = mutual_info_classif(X, y, random_state=RANDOM_SEED)
    mi = mi / max(mi.max(), 1e-9)                     # skala względna: 1.0 = najsilniejsza
    corr_target = X.apply(lambda c: abs(np.corrcoef(c, y)[0, 1]) if c.std() > 0 else 0.0)
    cm = X.corr().abs()
    np.fill_diagonal(cm.values, 0.0)
    rows = []
    for i, col in enumerate(X.columns):
        partner = cm[col].idxmax() if len(cm) > 1 else None
        rows.append({
            "feature": col,
            "mutual_info": float(mi[i]),
            "corr_target": float(corr_target[col]),
            "max_corr_other": float(cm[col].max()) if len(cm) > 1 else 0.0,
            "corr_partner": partner,
            "skew": float(X[col].skew()),
            "n_unique": int(X[col].nunique()),
        })
    return pd.DataFrame(rows).sort_values("mutual_info", ascending=False)


def analyze(df: pd.DataFrame, target: str, guessed: bool = False) -> dict:
    X, y = _prepare(df, target)
    if X.shape[1] == 0:
        return {"error": "brak cech po przygotowaniu"}
    feats = per_feature(X, y)
    signal = linear_signal_share(X, y)
    cm = X.corr().abs()
    np.fill_diagonal(cm.values, 0.0)
    pairs = [(a, b, float(cm.loc[a, b])) for i, a in enumerate(cm.columns)
             for b in cm.columns[i + 1:] if cm.loc[a, b] > REDUNDANCY_THRESHOLD]
    return {
        "target": target, "target_guessed": guessed,
        "n_features": int(X.shape[1]), "n_rows_used": int(len(X)),
        "features": feats.to_dict("records"),
        "linear_signal": signal,
        "redundant_pairs": pairs,
        "zero_information": [r["feature"] for r in feats.to_dict("records")
                             if r["mutual_info"] < ZERO_INFO_THRESHOLD],
    }


def format_for_prompt(a: dict, top: int = 15) -> str:
    if not a or a.get("error"):
        return ""
    s = a["linear_signal"]
    lines = ["", "MEASURED FEATURE RELATIONS (computed, not estimated):"]
    if a.get("target_guessed"):
        lines.append(f"  (target column guessed as '{a['target']}' - correct it if wrong)")
    lines.append(f"  {'feature':22}{'signal':>8}{'corr_y':>8}{'max_corr_other':>16}{'skew':>8}{'unique':>8}")
    for r in a["features"][:top]:
        partner = f" ({r['corr_partner']})" if r["max_corr_other"] > REDUNDANCY_THRESHOLD else ""
        lines.append(f"  {str(r['feature'])[:22]:22}{r['mutual_info']:8.3f}{r['corr_target']:8.3f}"
                     f"{r['max_corr_other']:16.3f}{r['skew']:8.2f}{r['n_unique']:8d}{partner}")
    if len(a["features"]) > top:
        lines.append(f"  ... and {len(a['features']) - top} more features")
    if s.get("nonlinear_gain") is not None:
        gain = s["nonlinear_gain"]
        if gain <= 0:
            verdict = ("A LINEAR model already matches or beats a flexible one here. "
                       "Prefer LogisticRegression / LinearSVC; added complexity is unlikely to pay.")
        elif gain < 0.02:
            verdict = ("A flexible model buys almost nothing. A linear model is competitive "
                       "and cheaper to fit and explain.")
        elif gain < 0.05:
            verdict = "A flexible model helps moderately. Both families are worth trying."
        else:
            verdict = ("The relationship is clearly NON-LINEAR. Tree ensembles or kernel "
                       "methods should be preferred over linear models.")
        lines += ["",
                  f"  Non-linearity gain: {gain:+.4f} accuracy   "
                  f"(linear {s['linear']:.4f}, flexible {s['nonlinear']:.4f}, "
                  f"majority class {s['baseline']:.4f})",
                  f"  {verdict}"]
    lines.append(f"  Redundant pairs (|r|>{REDUNDANCY_THRESHOLD}): {len(a['redundant_pairs'])}")
    lines.append(f"  Zero-information features: {len(a['zero_information'])} of {a['n_features']}")
    lines.append("")
    return "\n".join(lines)
