"""
Weryfikacja przestrzeni akcji: czy pola specyfikacji pipeline'u w ogóle tłumaczą wynik.

Pytanie: gdyby akcje pętli poprawy były deterministycznymi mutacjami specyfikacji
(zamiast próśb do LLM-a), to czy byłoby czego szukać? Odpowiedź jest niezależna od
kontrolera i od LLM-a, więc da się ją uzyskać lokalnie, bez kosztów API.

Metoda: dla każdego zbioru wyliczamy siatkę specyfikacji, mierzymy accuracy każdej,
a potem liczymy eta-kwadrat — ile wariancji wyniku tłumaczy każde POLE specyfikacji.
Poziom odniesienia z permutacji etykiet pola.

Interpretacja:
  iloraz >> 1  -> pole ma znaczenie, kontroler ma czego szukać
  iloraz ~ 1   -> pole nie ma znaczenia na tym zbiorze (kandydat na warunek wstępny)

Użycie:
    python -m analysis.action_space_signal
    python -m analysis.action_space_signal --datasets cmc --max-rows 1500
"""

import argparse
import itertools
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlagents.paths import RESULTS_DIR, SUITE_CC18

warnings.filterwarnings("ignore")

ZBIORY_DOMYSLNE = ["cmc", "steel-plates-fault", "mfeat-morphological"]
N_SPLITS = 3
MAX_ROWS = 2000


def komponenty():
    from sklearn.decomposition import PCA
    from sklearn.ensemble import (ExtraTreesClassifier, HistGradientBoostingClassifier,
                                  RandomForestClassifier)
    from sklearn.feature_selection import SelectKBest, VarianceThreshold, mutual_info_classif
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.preprocessing import (MinMaxScaler, PowerTransformer, RobustScaler,
                                       StandardScaler)
    from sklearn.svm import SVC

    return {
        "scaler": {
            "brak": None,
            "Standard": StandardScaler(),
            "MinMax": MinMaxScaler(),
            "Robust": RobustScaler(),
            "Power": PowerTransformer(),
        },
        "selector": {
            "brak": None,
            "KBest50": SelectKBest(mutual_info_classif),   # k ustawiane per zbiór
            "Wariancja": VarianceThreshold(0.01),
            "PCA": PCA(n_components=0.95),
        },
        "sampler": {
            "brak": "brak",
            "SMOTE": "SMOTE",
            "Undersampling": "Undersampling",
            "class_weight": "class_weight",
        },
        "model": {
            "LogReg": lambda cw: LogisticRegression(max_iter=1000, class_weight=cw),
            "SVC": lambda cw: SVC(class_weight=cw),
            "RandomForest": lambda cw: RandomForestClassifier(n_estimators=100, random_state=0,
                                                              class_weight=cw, n_jobs=1),
            "ExtraTrees": lambda cw: ExtraTreesClassifier(n_estimators=100, random_state=0,
                                                         class_weight=cw, n_jobs=1),
            "HistGB": lambda cw: HistGradientBoostingClassifier(random_state=0),
            "KNN": lambda cw: KNeighborsClassifier(),
        },
    }


def zbuduj(spec: dict, kat: dict, n_features: int):
    """Specyfikacja -> obiekt sklearn/imblearn Pipeline."""
    from sklearn.base import clone
    from sklearn.pipeline import Pipeline as SkPipeline
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
    from imblearn.under_sampling import RandomUnderSampler

    kroki = []
    sc = kat["scaler"][spec["scaler"]]
    if sc is not None:
        kroki.append(("scaler", clone(sc)))

    sel = kat["selector"][spec["selector"]]
    if sel is not None:
        sel = clone(sel)
        if spec["selector"] == "KBest50":
            sel.set_params(k=max(1, n_features // 2))
        kroki.append(("selector", sel))

    samp = spec["sampler"]
    cw = "balanced" if samp == "class_weight" else None
    if samp == "SMOTE":
        kroki.append(("sampler", SMOTE(random_state=0, k_neighbors=3)))
    elif samp == "Undersampling":
        kroki.append(("sampler", RandomUnderSampler(random_state=0)))

    model = kat["model"][spec["model"]](cw)
    kroki.append(("model", model))

    Klasa = ImbPipeline if samp in ("SMOTE", "Undersampling") else SkPipeline
    return Klasa(steps=kroki)


def wczytaj(nazwa: str, max_rows: int):
    cfg = yaml.safe_load((SUITE_CC18 / nazwa / "config.yaml").read_text(encoding="utf-8"))
    df = pd.read_csv(SUITE_CC18 / nazwa / cfg["dataset_path"])
    cel = cfg["target_column"] if cfg["target_column"] in df.columns else df.columns[-1]
    if len(df) > max_rows:
        df = df.groupby(cel, group_keys=False).apply(
            lambda g: g.sample(min(len(g), max(3, int(max_rows * len(g) / len(df)))), random_state=0))
    y = df[cel]
    X = df.drop(columns=[cel]).apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median(numeric_only=True)).fillna(0.0)
    licz = y.value_counts()
    zostaw = y.isin(licz[licz >= N_SPLITS * 2].index)
    return X[zostaw.to_numpy()], y[zostaw.to_numpy()]


def eta2(df: pd.DataFrame, pole: str, wynik: str = "accuracy") -> float:
    m = df[wynik].mean()
    between = sum(len(g) * (g[wynik].mean() - m) ** 2 for _, g in df.groupby(pole))
    within = sum(((g[wynik] - g[wynik].mean()) ** 2).sum() for _, g in df.groupby(pole))
    return between / (between + within) if (between + within) > 0 else np.nan


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=ZBIORY_DOMYSLNE)
    ap.add_argument("--max-rows", type=int, default=MAX_ROWS)
    ap.add_argument("--perms", type=int, default=300)
    args = ap.parse_args()

    from sklearn.model_selection import StratifiedKFold, cross_val_score

    kat = komponenty()
    pola = ["scaler", "selector", "sampler", "model"]
    siatka = [dict(zip(pola, v)) for v in itertools.product(*[kat[p].keys() for p in pola])]
    print(f"specyfikacji na zbiór: {len(siatka)}\n")

    wszystko = []
    for nazwa in args.datasets:
        X, y = wczytaj(nazwa, args.max_rows)
        print(f"=== {nazwa}: {X.shape[0]}x{X.shape[1]}, klas {y.nunique()} ===", flush=True)
        cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=0)
        t0 = time.time()
        wyniki = []
        for i, spec in enumerate(siatka, 1):
            try:
                pipe = zbuduj(spec, kat, X.shape[1])
                acc = float(np.mean(cross_val_score(pipe, X, y, cv=cv, scoring="accuracy", n_jobs=4)))
            except Exception:
                acc = np.nan
            wyniki.append({**spec, "dataset": nazwa, "accuracy": acc})
            if i % 40 == 0:
                print(f"  {i}/{len(siatka)}  ({time.time()-t0:.0f}s)", flush=True)
        d = pd.DataFrame(wyniki).dropna(subset=["accuracy"])
        wszystko.append(d)
        print(f"  policzono {len(d)}/{len(siatka)} w {time.time()-t0:.0f}s, "
              f"najlepsza {d.accuracy.max():.4f}, najgorsza {d.accuracy.min():.4f}\n", flush=True)

    df = pd.concat(wszystko, ignore_index=True)
    out = RESULTS_DIR / "action_space_signal.csv"
    df.to_csv(out, index=False)

    rng = np.random.RandomState(0)
    print("=" * 76)
    print("ILE WARIANCJI WYNIKU TŁUMACZY KAŻDE POLE SPECYFIKACJI")
    print("=" * 76)
    print(f"\n{'zbiór':22} " + " ".join(f"{p:>16}" for p in pola))
    for nazwa, g in df.groupby("dataset"):
        cells = []
        for p in pola:
            e = eta2(g, p)
            null = []
            for _ in range(args.perms):
                g2 = g.copy()
                g2[p] = rng.permutation(g2[p].to_numpy())
                null.append(eta2(g2, p))
            nb = float(np.mean(null))
            cells.append(f"{e:8.3f} ({e/nb:4.1f}x)")
        print(f"{nazwa:22} " + " ".join(f"{c:>16}" for c in cells))

    print("\niloraz >> 1 = pole ma znaczenie; ~1 = nie ma\n")
    print("Najlepsza specyfikacja na zbiór:")
    for nazwa, g in df.groupby("dataset"):
        b = g.loc[g.accuracy.idxmax()]
        print(f"  {nazwa:22} {b.accuracy:.4f}  "
              f"scaler={b.scaler}, selector={b.selector}, sampler={b.sampler}, model={b.model}")
    print(f"\nZapisano: {out}")


if __name__ == "__main__":
    main()
