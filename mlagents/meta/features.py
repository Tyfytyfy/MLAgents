"""Metacechy zbioru danych — wektor kontekstu dla kontrolerów kontekstowych.

Cechy są celowo tanie (liczone raz na przebieg, bez trenowania modeli poza dwoma
landmarkerami na próbce) i znormalizowane do okolic [0, 1], żeby model liniowy
w LinTS/LinUCB nie był zdominowany przez skalę pojedynczej cechy.
"""

import numpy as np
import pandas as pd

# Kolejność jest częścią kontraktu — indeksy wektora muszą być stabilne między przebiegami.
META_FEATURE_NAMES = [
    "log_n_samples",      # log10(liczba wierszy) / 5
    "log_n_features",     # log10(liczba kolumn) / 3
    "n_classes",          # liczba klas / 10
    "pct_categorical",    # udział kolumn kategorycznych
    "imbalance_ratio",    # najmniejsza klasa / największa klasa
    "class_entropy",      # entropia rozkładu klas / log(liczba klas)
    "mean_abs_corr",      # średnia |korelacja| między cechami numerycznymi
    "pct_missing",        # udział brakujących komórek
    "landmark_stump",     # accuracy pnia decyzyjnego (3-fold)
    "landmark_nb",        # accuracy naiwnego Bayesa (3-fold)
]

LANDMARK_SAMPLE_LIMIT = 2000
CATEGORICAL_UNIQUE_LIMIT = 10


def _landmarks(X: pd.DataFrame, y: pd.Series) -> tuple[float, float]:
    """Dwa tanie landmarkery: pień decyzyjny i naiwny Bayes, 3-fold na próbce."""
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.naive_bayes import GaussianNB
    from sklearn.model_selection import cross_val_score

    Xn = X.select_dtypes(include=[np.number])
    if Xn.shape[1] == 0 or len(Xn) < 15:
        return 0.0, 0.0

    Xn = Xn.fillna(Xn.median(numeric_only=True)).fillna(0.0)
    if len(Xn) > LANDMARK_SAMPLE_LIMIT:
        idx = np.random.RandomState(0).choice(len(Xn), LANDMARK_SAMPLE_LIMIT, replace=False)
        Xn, ys = Xn.iloc[idx], y.iloc[idx]
    else:
        ys = y

    # cross_val_score wymaga >=3 przykładów na klasę. Zamiast rezygnować z landmarkera
    # na zbiorach z bardzo rzadkimi klasami (np. wine-quality), odrzucamy same rzadkie
    # klasy — landmarker ma mierzyć separowalność, a nie być dokładną ewaluacją.
    counts = ys.value_counts()
    rare = counts[counts < 3].index
    if len(rare):
        keep = ~ys.isin(rare)
        Xn, ys = Xn[keep.to_numpy()], ys[keep.to_numpy()]
    if ys.nunique() < 2 or len(ys) < 15:
        return 0.0, 0.0

    out = []
    for model in (DecisionTreeClassifier(max_depth=1, random_state=0), GaussianNB()):
        try:
            out.append(float(np.mean(cross_val_score(model, Xn, ys, cv=3, scoring="accuracy"))))
        except Exception:
            out.append(0.0)
    return out[0], out[1]


def extract_meta_features(df: pd.DataFrame, target_column: str | None = None) -> dict:
    """Zwraca słownik metacech. Odporny na braki i kolumny nienumeryczne."""
    if target_column is None or target_column not in df.columns:
        target_column = df.columns[-1]

    y = df[target_column]
    X = df.drop(columns=[target_column])
    n, p = len(df), max(X.shape[1], 1)

    n_cat = sum(1 for c in X.columns
                if X[c].dtype == object or X[c].nunique(dropna=True) <= CATEGORICAL_UNIQUE_LIMIT)

    freq = y.value_counts(normalize=True)
    n_classes = max(len(freq), 1)
    imbalance = float(freq.min() / freq.max()) if len(freq) > 1 else 1.0
    entropy = float(-(freq * np.log(freq.clip(lower=1e-12))).sum())
    entropy_norm = entropy / np.log(n_classes) if n_classes > 1 else 0.0

    Xn = X.select_dtypes(include=[np.number])
    if Xn.shape[1] >= 2:
        corr = Xn.corr().abs().to_numpy()
        iu = np.triu_indices_from(corr, k=1)
        vals = corr[iu]
        vals = vals[~np.isnan(vals)]
        mean_abs_corr = float(vals.mean()) if vals.size else 0.0
    else:
        mean_abs_corr = 0.0

    stump, nb = _landmarks(X, y)

    return {
        "log_n_samples":   float(np.log10(max(n, 1)) / 5.0),
        "log_n_features":  float(np.log10(max(p, 1)) / 3.0),
        "n_classes":       float(min(n_classes, 30) / 10.0),
        "pct_categorical": float(n_cat / p),
        "imbalance_ratio": imbalance,
        "class_entropy":   float(entropy_norm),
        "mean_abs_corr":   mean_abs_corr,
        "pct_missing":     float(df.isna().to_numpy().mean()),
        "landmark_stump":  stump,
        "landmark_nb":     nb,
        # poniższe NIE wchodzi do wektora kontekstu (nie ma go w META_FEATURE_NAMES) —
        # służy wyłącznie warunkom wstępnym w strategy_contract
        "n_text_columns":  int(sum(1 for c in X.columns if X[c].dtype == object)),
    }


def meta_vector(meta: dict) -> np.ndarray:
    """Słownik metacech -> wektor w ustalonej kolejności (braki jako 0)."""
    return np.array([float(meta.get(k, 0.0)) for k in META_FEATURE_NAMES], dtype=float)
