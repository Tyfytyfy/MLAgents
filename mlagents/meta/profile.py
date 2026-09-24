"""Profil zbioru jako tekst — wejscie dla LLM-a tam, gdzie ma postawic hipoteze.

Zmierzone (analysis/open_portfolio.py, 60 zbiorow): LLM proszony o SZESC modeli z calego
ekosystemu wybiera portfel lepszy od stalej szostki o +0,006 (p = 0,023) przy tym samym
budzecie dopasowan. Ten sam LLM proszony o JEDEN pipeline wypada gorzej od sondy o 0,012
(p = 0,0005). Wniosek: profil warto podawac tam, gdzie LLM ma ROZSZERZAC zbior kandydatow,
a nie zastepowac pomiar.

Ten modul buduje wylacznie tekst profilu. Nie wola modelu i nie podejmuje decyzji.
"""

import numpy as np
import pandas as pd

from mlagents.meta.features import extract_meta_features

MAX_ROWS = 5000


def dataset_profile(csv_path: str, target: str | None = None, description: str = "",
                    with_names: bool = True, max_rows: int = MAX_ROWS) -> str:
    df = pd.read_csv(csv_path)
    if target is None or target not in df.columns:
        target = df.columns[-1]
    df = df.dropna(subset=[target])
    if len(df) > max_rows:
        df = df.sample(max_rows, random_state=0)
    X, y = df.drop(columns=[target]), df[target]
    meta = extract_meta_features(df, target)

    lines = [f"Rows: {len(df)}   Features: {X.shape[1]}   Classes: {y.nunique()}   "
             f"rows/features = {len(df) / max(X.shape[1], 1):.1f}"]
    freq = y.value_counts(normalize=True)
    lines.append(f"Class balance: min/max = {freq.min() / freq.max():.2f}, "
                 f"normalised entropy = {meta['class_entropy']:.2f}")
    num = X.select_dtypes(include=[np.number])
    lines.append(f"Numeric columns: {num.shape[1]}, non-numeric: {X.shape[1] - num.shape[1]}, "
                 f"missing values: {100 * meta['pct_missing']:.1f}%")
    lines.append(f"Mean |correlation| between numeric features: {meta['mean_abs_corr']:.2f}")
    lines.append(f"Landmarks (accuracy): decision stump {meta['landmark_stump']:.3f}, "
                 f"naive Bayes {meta['landmark_nb']:.3f}")
    if num.shape[1]:
        sk = num.skew(numeric_only=True).abs()
        far = ((num - num.mean()).abs() > 3 * num.std()).mean().mean()
        disc = sum(1 for c in num.columns if num[c].nunique() <= 10)
        lines.append(f"Numeric distributions: median |skew| = {sk.median():.2f}, max |skew| = {sk.max():.2f}, "
                     f"values beyond 3 sd = {100 * far:.1f}%, columns with <=10 distinct values: "
                     f"{disc}/{num.shape[1]}")
        rng = (num.max() - num.min()).replace(0, np.nan)
        if rng.notna().any():
            lines.append(f"Feature scales differ by a factor of about {float(rng.max() / rng.min()):.0f}")
    key = X.astype(str).agg("|".join, axis=1)
    g = pd.DataFrame({"k": key, "y": y}).groupby("k")["y"]
    dup = [s for _, s in g if len(s) > 1]
    n_dup = sum(len(s) for s in dup)
    wrong = sum(len(s) - s.value_counts().iloc[0] for s in dup)
    lines.append(f"Rows with an exact duplicate: {n_dup} ({100 * n_dup / len(df):.1f}%), "
                 f"of those with a conflicting label: {wrong}")
    if with_names:
        names = ", ".join(list(X.columns)[:15]) + ("…" if X.shape[1] > 15 else "")
        lines.append(f"Column names: {names}")
        if description:
            lines.append("Dataset description (head): " + description[:500].replace("\n", " "))
    return "\n".join(lines)
