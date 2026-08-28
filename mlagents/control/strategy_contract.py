"""Deterministyczna warstwa kontroli strategii poprawy.

Trzy niezależne mechanizmy, wszystkie bez wywołań LLM:

1. WARUNKI WSTĘPNE  — strategia, która na danym zbiorze nie ma prawa nic zmienić,
   nie trafia w ogóle do puli wyboru. Pomiar na 269 zapisanych decyzjach: 29% z nich
   naruszało warunek, a ich skuteczność była 1,8x niższa od pozostałych.

2. CONTRACT         — po generacji sprawdzamy, czy żądana strategia FAKTYCZNIE
   znalazła odzwierciedlenie w kodzie. Pomiar: class_balancing realizowało się
   w 22% użyć, encoding_method w 28%. Etykieta akcji nie odpowiadała akcji.

3. ODCISK KONFIGURACJI — zamiast MD5 całego pliku porównujemy zestaw użytych klas
   sklearn. MD5 wykrywał 30% powtórzeń, odcisk wykrywa 57%.
"""

import re

# ---------------------------------------------------------------------------
# Rozpoznawanie elementów pipeline'u
# ---------------------------------------------------------------------------

COST_PATTERNS = {
    "model": r"\b(SVC|RandomForestClassifier|GradientBoostingClassifier|LogisticRegression|"
             r"KNeighborsClassifier|ExtraTreesClassifier|MLPClassifier|DecisionTreeClassifier|"
             r"GaussianNB|XGBClassifier|LGBMClassifier|AdaBoostClassifier|HistGradientBoostingClassifier)\b",
    "skaler": r"\b(StandardScaler|MinMaxScaler|RobustScaler|Normalizer|PowerTransformer|QuantileTransformer)\b",
    "koder": r"\b(OneHotEncoder|OrdinalEncoder|TargetEncoder|get_dummies|BinaryEncoder)\b",
    "sampler": r"\b(SMOTE|SMOTENC|ADASYN|RandomOverSampler|RandomUnderSampler|"
               r"class_weight|compute_sample_weight)\b",
    "selekcja": r"\b(SelectKBest|RFE|RFECV|VarianceThreshold|SelectFromModel|PCA)\b",
    "imputer": r"\b(KNNImputer|SimpleImputer|IterativeImputer)\b",
    "tuning": r"\b(optuna|GridSearchCV|RandomizedSearchCV)\b",
}

TREE_MODELS = r"RandomForest|GradientBoosting|DecisionTree|ExtraTrees|AdaBoost|" \
                    r"HistGradient|XGB|LGBM|CatBoost"
SCALE_SENSITIVE_MODELS = r"SVC|KNeighbors|MLPClassifier|LogisticRegression"


def components(kod: str) -> dict[str, set[str]]:
    return {nazwa: set(re.findall(wzor, kod or "")) for nazwa, wzor in COST_PATTERNS.items()}


def _normalize(tekst: str) -> str:
    """Usuwa komentarze i białe znaki, żeby porównanie ignorowało kosmetykę."""
    bez_kom = re.sub(r"#.*", "", tekst or "")
    return re.sub(r"\s+", "", bez_kom)


def config_fingerprint(kod: str) -> str:
    """Semantyczny odcisk pipeline'u — niewrażliwy na komentarze i nazwy zmiennych.

    Poza zestawem klas sklearn uwzględnia znormalizowaną sekcję HYPERPARAMETERS,
    bo strategia HYPERPARAMETERS zmienia wartości, a nie klasy — bez tego jej efekt
    byłby błędnie uznawany za duplikat.
    """
    import hashlib
    e = components(kod)
    czesci = [f"{k}:{','.join(sorted(v))}" for k, v in sorted(e.items())]
    hp = _normalize(extract_section_body(kod, "HYPERPARAMETERS"))
    czesci.append("hp:" + hashlib.md5(hp.encode()).hexdigest()[:12])
    return "|".join(czesci)


def model_family(kod: str) -> str:
    if re.search(SCALE_SENSITIVE_MODELS, kod or ""):
        return "wrazliwy_na_skale"
    if re.search(TREE_MODELS, kod or ""):
        return "drzewiasty"
    return "nieznany"


# ---------------------------------------------------------------------------
# 1. Warunki wstępne
# ---------------------------------------------------------------------------

BALANCE_THRESHOLD = 0.8      # imbalance_ratio powyżej = klasy praktycznie równe
N_FEATURES_THRESHOLD = 0.30       # log_n_features poniżej = za mało cech na selekcję


def blocking_reason(strategia: str, dataset_meta: dict | None, kod: str | None,
                  kolumny_tekstowe: int | None = None) -> str | None:
    """Zwraca powód, dla którego strategia nie ma sensu, albo None jeśli wolno jej użyć."""
    m = dataset_meta or {}

    if strategia == "encoding_method":
        # jeśli znamy liczbę kolumn tekstowych, jest to rozstrzygające;
        # inaczej opieramy się na udziale kolumn kategorycznych
        if kolumny_tekstowe is not None:
            if kolumny_tekstowe == 0:
                return "brak kolumn tekstowych — nie ma czego kodować"
        elif m.get("pct_categorical", 1.0) < 0.05:
            return "brak kolumn kategorycznych — nie ma czego kodować"

    if strategia == "class_balancing" and m.get("imbalance_ratio", 0.0) > BALANCE_THRESHOLD:
        return f"klasy praktycznie zrównoważone (imbalance_ratio={m.get('imbalance_ratio'):.2f})"

    if strategia == "scaling_method" and kod and model_family(kod) == "drzewiasty":
        return "aktualny model jest drzewiasty — nieczuły na skalowanie"

    if strategia == "feature_selection" and m.get("log_n_features", 1.0) < N_FEATURES_THRESHOLD:
        return "za mało cech, żeby selekcja miała sens"

    return None


def available_strategies(wszystkie: list[str], dataset_meta: dict | None, kod: str | None,
                       kolumny_tekstowe: int | None = None) -> tuple[list[str], dict[str, str]]:
    """Dzieli pulę strategii na dopuszczone i zablokowane (z powodami).

    Gdyby warunki odrzuciły wszystko, zwracamy pełną pulę — lepiej wybrać cokolwiek
    niż zatrzymać pętlę.
    """
    blokady = {}
    dozwolone = []
    for s in wszystkie:
        powod = blocking_reason(s, dataset_meta, kod, kolumny_tekstowe)
        (blokady.__setitem__(s, powod) if powod else dozwolone.append(s))
    return (dozwolone or list(wszystkie)), blokady


# ---------------------------------------------------------------------------
# 2. Kontrakt strategii
# ---------------------------------------------------------------------------

# strategia -> (element pipeline'u, tryb)
#   "pojawia_sie" — element musi wystąpić w nowym kodzie
#   "zmienia_sie" — zestaw elementów musi się różnić od poprzedniego kodu
CONTRACT = {
    "class_balancing":     ("sampler", "pojawia_sie"),
    "feature_selection":   ("selekcja", "pojawia_sie"),
    "encoding_method":     ("koder", "zmienia_sie"),
    "scaling_method":      ("skaler", "zmienia_sie"),
    "ALGORITHM_SELECTION": ("model", "zmienia_sie"),
    "HYPERPARAMETERS":     ("tuning", "pojawia_sie"),
}

HINTS = {
    "class_balancing": ["SMOTE zastosowane wewnątrz foldu walidacji krzyżowej",
                        "class_weight='balanced' w estymatorze",
                        "RandomUnderSampler dla klasy dominującej"],
    "feature_selection": ["SelectKBest z mutual_info_classif",
                          "SelectFromModel na podstawie ważności cech",
                          "VarianceThreshold dla cech o niskiej wariancji"],
    "encoding_method": ["OneHotEncoder zamiast OrdinalEncoder", "TargetEncoder",
                        "inna obsługa rzadkich poziomów"],
    "scaling_method": ["RobustScaler zamiast StandardScaler", "MinMaxScaler",
                       "PowerTransformer dla cech skośnych"],
    "ALGORITHM_SELECTION": ["inna rodzina modelu niż dotychczasowa",
                            "model zespołowy zamiast pojedynczego"],
    "HYPERPARAMETERS": ["szersze zakresy w Optunie", "więcej prób", "inne hiperparametry"],
}


def check_contract(strategia: str, kod_przed: str | None, kod_po: str) -> tuple[bool, str]:
    """Czy żądana strategia znalazła odzwierciedlenie w kodzie."""
    if strategia not in CONTRACT:
        return True, ""
    element, tryb = CONTRACT[strategia]
    po = components(kod_po)[element]
    przed = components(kod_przed)[element] if kod_przed else set()

    if tryb == "pojawia_sie":
        if po - przed:
            return True, ""
        return False, (f"strategia '{strategia}' wymaga wprowadzenia elementu typu '{element}', "
                       f"a w kodzie nie pojawił się żaden nowy "
                       f"(obecne: {sorted(po) or 'brak'})")
    if przed != po:
        return True, ""
    return False, (f"strategia '{strategia}' wymaga ZMIANY elementu typu '{element}', "
                   f"a zestaw pozostał ten sam ({sorted(po) or 'brak'})")


def contract_feedback(strategia: str, powod: str, sekcja_nazwa: str, sekcja_tresc: str,
                       wyprobowane_odciski: list[str]) -> str:
    """Konkretna informacja zwrotna dla generatora — zamiast 'bądź inny'."""
    opcje = "\n".join(f"  - {o}" for o in HINTS.get(strategia, []))
    historia = "\n".join(f"  {i}. {o}" for i, o in enumerate(wyprobowane_odciski[-6:], 1)) or "  (brak)"
    return f"""
STRATEGIA NIEZREALIZOWANA — kod trzeba wygenerować ponownie.

Co jest nie tak:
{powod}

Aktualna sekcja {sekcja_nazwa} w CAŁOŚCI (to jest miejsce do zmiany):
```python
{sekcja_tresc}
```

Konfiguracje już wypróbowane w tym przebiegu — NIE powtarzaj żadnej:
{historia}

Konkretne opcje realizacji '{strategia}', których jeszcze nie użyto:
{opcje}

Wygeneruj kod, który realnie realizuje '{strategia}'. Reszta pipeline'u ma zostać bez zmian.
"""


def extract_section_body(kod: str, nazwa: str) -> str:
    m = re.search(rf"=== {nazwa}_START ===(.*?)=== {nazwa}_END ===", kod or "", re.S)
    return m.group(1).strip() if m else ""


STRATEGY_SECTION = {
    "class_balancing": "FEATURE_ENGINEERING",
    "feature_selection": "FEATURE_ENGINEERING",
    "encoding_method": "FEATURE_ENGINEERING",
    "scaling_method": "FEATURE_ENGINEERING",
    "ALGORITHM_SELECTION": "ALGORITHM_SELECTION",
    "HYPERPARAMETERS": "HYPERPARAMETERS",
}
