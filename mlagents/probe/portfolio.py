"""Deterministyczna sonda portfelowa — mierzy kilka pipeline'ów zanim ruszy pętla.

Motywacja pomiarowa. Na `mfeat-morphological` agent osiągnął 0,7190 we wszystkich trzech
seedach, a rekord padał w iteracji 0 i nigdy nie był poprawiany. Powód: `LogisticRegression`
nie została zaproponowana ani razu w 47 generacjach, mimo że na tym zbiorze wygrywa
(0,7315). Pętla nie może odkryć hipotezy, której LLM nie postawi — i żadna funkcja nagrody
tego nie naprawi.

Sonda niczego nie wybiera. Mierzy ustalony zestaw pipeline'ów i przekazuje ranking dalej,
żeby LLM zaczynał od zmierzonych punktów zamiast od priora. Zero wywołań API.

Zmierzone na siatce 480 specyfikacji (analysis/action_space_signal.py): jeśli sonda
raportuje TRZY najlepsze modele, to na wszystkich trzech badanych zbiorach wśród nich
znajduje się model prowadzący do optimum dwuwymiarowego (model × skaler). Przy raportowaniu
tylko jednego najlepszego optimum bywa nieosiągalne — na `cmc` różnica sięga 2,9 pp.

Skalowanie w sondzie jest konieczne: bez niego modele odległościowe (SVC, KNN, LogReg)
wypadają z rankingu przez różnice skal cech, a to one wygrywają na dwóch z trzech zbiorów.

Protokół jest ten sam co w mlagents/codegen/evaluation_template.py, więc liczby z sondy
i z iteracji pętli są bezpośrednio porównywalne.
"""

import time

import numpy as np
import pandas as pd

from mlagents.codegen.evaluation_template import N_SPLITS, RANDOM_SEED, TEST_FRACTION

TOP_K = 3

# Import i wywolanie dla kazdego modelu sondy — w formacie, ktorego uzywa
# target_analysis["recommended_algorithms"], zeby dalo sie te liste przepisac pomiarem.
MODEL_SPECS = {
    "LogisticRegression": ("from sklearn.linear_model import LogisticRegression",
                           "model = LogisticRegression(max_iter=1000, random_state=42)"),
    "SVC": ("from sklearn.svm import SVC",
            "model = SVC(probability=True, random_state=42)"),
    "KNeighborsClassifier": ("from sklearn.neighbors import KNeighborsClassifier",
                             "model = KNeighborsClassifier()"),
    "RandomForestClassifier": ("from sklearn.ensemble import RandomForestClassifier",
                               "model = RandomForestClassifier(n_estimators=100, random_state=42)"),
    "ExtraTreesClassifier": ("from sklearn.ensemble import ExtraTreesClassifier",
                             "model = ExtraTreesClassifier(n_estimators=100, random_state=42)"),
    "HistGradientBoostingClassifier": ("from sklearn.ensemble import HistGradientBoostingClassifier",
                                       "model = HistGradientBoostingClassifier(random_state=42)"),
}
MAX_ROWS = 20000          # sonda ma być tania; większe zbiory podpróbkowujemy


def default_models() -> dict:
    """Po jednym przedstawicielu każdej rodziny — liniowy, jądrowy, sąsiedztwo,
    dwa lasy i boosting. Domyślne hiperparametry; strojenie to zadanie pętli."""
    from sklearn.ensemble import (ExtraTreesClassifier, HistGradientBoostingClassifier,
                                  RandomForestClassifier)
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import SVC
    return {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=RANDOM_SEED),
        "SVC": SVC(probability=True, random_state=RANDOM_SEED),
        "KNeighborsClassifier": KNeighborsClassifier(),
        "RandomForestClassifier": RandomForestClassifier(n_estimators=100,
                                                         random_state=RANDOM_SEED, n_jobs=-1),
        "ExtraTreesClassifier": ExtraTreesClassifier(n_estimators=100,
                                                     random_state=RANDOM_SEED, n_jobs=-1),
        "HistGradientBoostingClassifier": HistGradientBoostingClassifier(random_state=RANDOM_SEED),
    }


def default_scalers(with_scalers: bool = False) -> dict:
    """Domyślnie jeden skaler. `with_scalers=True` rozwija sondę do wariantu dwuwymiarowego,
    który na siatce zyskiwał tylko na jednym z trzech zbiorów (+0,0115 na cmc)."""
    from sklearn.preprocessing import (MinMaxScaler, PowerTransformer, RobustScaler,
                                       StandardScaler)
    if not with_scalers:
        return {"StandardScaler": StandardScaler()}
    return {"StandardScaler": StandardScaler(), "MinMaxScaler": MinMaxScaler(),
            "RobustScaler": RobustScaler(), "PowerTransformer": PowerTransformer()}


def _prepare(csv_path: str, target: str | None,
             split_seed: int | None = None) -> tuple[pd.DataFrame, pd.Series]:
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder
    df = pd.read_csv(csv_path)
    col = target if (target and target in df.columns) else df.columns[-1]
    df = df.dropna(subset=[col])
    if split_seed is not None:
        # Ten sam podział co w szablonie oceny, przed podpróbkowaniem: wiersze testowe nie mogą
        # wpłynąć na ranking, bo trafia on do promptów i wyznacza punkt startowy.
        selection, _ = train_test_split(np.arange(len(df)), test_size=TEST_FRACTION,
                                        random_state=split_seed, stratify=np.asarray(df[col]))
        df = df.iloc[selection]
    if len(df) > MAX_ROWS:
        df = df.groupby(col, group_keys=False).apply(
            lambda g: g.sample(max(N_SPLITS, int(MAX_ROWS * len(g) / len(df))),
                               random_state=RANDOM_SEED))
    X, y = df.drop(columns=[col]), df[col]
    for c in X.select_dtypes(include=["object", "category", "bool"]).columns:
        X[c] = LabelEncoder().fit_transform(X[c].astype(str))
    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median(numeric_only=True)).fillna(0)
    if y.dtype == "object" or str(y.dtype) == "category":
        y = pd.Series(LabelEncoder().fit_transform(y.astype(str)), index=y.index)
    keep = y.map(y.value_counts()) >= N_SPLITS
    return X[keep.values], y[keep.values]


def run_portfolio(csv_path: str, target: str | None = None, with_scalers: bool = False,
                  n_splits: int = N_SPLITS, time_budget: float = 300.0,
                  split_seed: int | None = None) -> list[dict]:
    """Zwraca listę {model, scaler, accuracy, std, seconds, n_splits}, posortowaną malejąco.

    Podane `split_seed` oznacza protokół z odłożonym testem: sonda widzi tylko wiersze selekcji,
    te same, które zostawia szablon oceny.
    """
    from sklearn.metrics import accuracy_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import Pipeline
    from sklearn.base import clone

    X, y = _prepare(csv_path, target, split_seed)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)
    splits = list(cv.split(X, y))

    results, started = [], time.time()
    for scaler_name, scaler in default_scalers(with_scalers).items():
        for model_name, estimator in default_models().items():
            if time.time() - started > time_budget:
                print(f"SONDA: przerwana po {time.time()-started:.0f}s (budżet {time_budget:.0f}s)")
                break
            t0, scores = time.time(), []
            try:
                pipe = Pipeline([("scaler", clone(scaler)), ("classifier", clone(estimator))])
                for tr, te in splits:
                    est = clone(pipe).fit(X.iloc[tr], y.iloc[tr])
                    scores.append(accuracy_score(y.iloc[te], est.predict(X.iloc[te])))
            except Exception as exc:
                print(f"SONDA: {model_name} + {scaler_name} -> {type(exc).__name__}")
                continue
            results.append({"model": model_name, "scaler": scaler_name,
                            "accuracy": float(np.mean(scores)), "std": float(np.std(scores)),
                            "seconds": round(time.time() - t0, 1), "n_splits": n_splits})
    return sorted(results, key=lambda r: r["accuracy"], reverse=True)


def format_for_prompt(results: list[dict], top_k: int = TOP_K) -> str:
    """Ranking dla LLM-a. Trzy najlepsze wyróżnione, ale podajemy wszystkie —
    informacja o tym, co NIE działa, jest równie użyteczna."""
    if not results:
        return ""
    lines = ["\nPOMIAR STARTOWY (sonda portfelowa, ten sam protokół co Twój kod):"]
    for i, r in enumerate(results, 1):
        mark = "  <-- jeden z najlepszych" if i <= top_k else ""
        lines.append(f"  {i}. {r['model']} + {r['scaler']}: accuracy "
                     f"{r['accuracy']:.4f} (+/- {r['std']:.4f}){mark}")
    lines.append(
        f"\nTo sa zmierzone wyniki na TYM zbiorze, nie przypuszczenia. Zacznij od jednego "
        f"z {top_k} najlepszych i ulepszaj go (skalowanie, balansowanie klas, selekcja cech, "
        f"strojenie hiperparametrow, inzynieria cech). Nie powtarzaj konfiguracji, ktora juz "
        f"jest wyzej zmierzona jako gorsza.\n")
    return "\n".join(lines)


def reconcile_recommendations(results: list[dict], suggested: list[dict] | None) -> list[dict]:
    """Przepisuje listę rekomendowanych algorytmów pomiarem, zachowując format.

    Bez tego w prompcie stoją obok siebie dwie sprzeczne informacje: heurystyczna
    rekomendacja `target_agent`, powstała ZANIM cokolwiek zmierzono, oraz ranking sondy.
    Zmierzone na `mfeat-morphological`: target_agent zalecił SVC / KNeighbors /
    GradientBoosting, sonda zmierzyła LogisticRegression jako najlepszą (0,7440 vs 0,7190),
    a wygenerowany kod użył SVC 34 razy i XGBoost 17 razy — LogisticRegression ani razu.
    Instrukcja wygrała z doklejonym pomiarem.

    Modele ZMIERZONE idą pierwsze, w kolejności wyniku. Propozycje LLM-a, których sonda
    nie testowała, zostają — dopisane niżej i oznaczone jako niezmierzone. Prior modelu
    ma dokładać kandydatów, a nie wypierać pomiar.
    """
    measured, seen = [], set()
    for r in results:
        name = r["model"]
        imp, code = MODEL_SPECS.get(name, ("", f"model = {name}()"))
        measured.append({
            "name": name,
            "reason": (f"ZMIERZONE na tym zbiorze: accuracy {r['accuracy']:.4f} "
                       f"(+/- {r['std']:.4f}) ze skalowaniem {r['scaler']}"),
            "import": imp, "model_code": code,
            "measured_accuracy": r["accuracy"],
        })
        seen.add(name)

    extra = []
    for s in (suggested or []):
        if isinstance(s, dict) and s.get("name") and s["name"] not in seen:
            s = dict(s)
            s["reason"] = f"NIEZMIERZONE (propozycja z analizy danych): {s.get('reason', '')}"
            extra.append(s)
    return measured + extra
