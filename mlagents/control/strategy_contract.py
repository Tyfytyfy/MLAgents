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
    # Poszerzone 2026-10-27: wzorzec lapal tylko szesc klas sklearn, a generator czesto
    # selekcjonuje RECZNIE przez X.drop(columns=[...]). Na 14 niezgodnosciach akcji
    # feature_selection 10 mialo pole 'selekcja' puste przed I po, czyli sprawdzenie nie
    # moglo wypasc pozytywnie; inspekcja 4 z nich pokazala 3 prawdziwe selekcje recznie.
    # Lista odrzuconych kolumn wchodzi do dopasowania, zeby zmiana skladu byla widoczna.
    "selekcja": r"(?:\b(?:SelectKBest|RFE|RFECV|VarianceThreshold|SelectFromModel|PCA|"
                r"SelectPercentile|SequentialFeatureSelector|mutual_info_classif)\b"
                r"|drop\(columns\s*=\s*(?:\[[^\]]{0,200}\]|\w+))",
    "imputer": r"\b(KNNImputer|SimpleImputer|IterativeImputer)\b",
    "tuning": r"\b(optuna|GridSearchCV|RandomizedSearchCV)\b",
    # cechy pochodne: nowe przypisania kolumn w ramce X
    "cechy": r"X\[['\"](\w+)['\"]\]\s*=(?!=)",
    # komponenty z rejestru sa oznaczone markerem; pole odczytujemy z rejestru w components()
    "komponent": r"# component: (\w+)",
    # Poszerzone 2026-10-27: wzorzec lapal TYLKO CalibratedClassifierCV, wiec kazda inna
    # regula decyzyjna byla niewidoczna. Na 49 niezgodnosciach akcji decision_rule
    # WSZYSTKIE 49 mialy pole 'decyzja' puste przed I po. Inspekcja 4 z nich: generator
    # pisal klase opakowujaca z predict_proba i wagami per klasa mnozonymi przed argmax,
    # dopasowanymi przez cross_val_predict out-of-fold - czyli prawdziwa regule decyzyjna.
    # Przed zmiana argmax nie wystepowal wcale, wiec jego pojawienie sie jest sygnalem.
    # ZNANE OGRANICZENIE: zbior {argmax} nie rozroznia ZMIANY wag przy tej samej regule -
    # ten sam problem, ktory dla zespolu rozwiazuje element_signature().
    "decyzja": r"\b(?:CalibratedClassifierCV|TunedThresholdClassifierCV|"
               r"FixedThresholdClassifier|argmax)\b",
    "zespol": r"\b(VotingClassifier|StackingClassifier|BaggingClassifier)\b",
}

# pole komponentu z rejestru -> klucz odcisku
_COMPONENT_FIELD_KEY = {"scaler": "skaler", "selector": "selekcja", "sampler": "sampler",
                        "model": "model", "decision": "decyzja"}

TREE_MODELS = r"RandomForest|GradientBoosting|DecisionTree|ExtraTrees|AdaBoost|" \
                    r"HistGradient|XGB|LGBM|CatBoost"
SCALE_SENSITIVE_MODELS = r"SVC|KNeighbors|MLPClassifier|LogisticRegression"


def components(kod: str) -> dict[str, set[str]]:
    out = {nazwa: set(re.findall(wzor, kod or "")) for nazwa, wzor in COST_PATTERNS.items()}
    # komponent z rejestru liczy sie jako wartosc pola, ktore rozszerza
    if out.get("komponent"):
        from mlagents.components.registry import get as get_component
        for name in list(out["komponent"]):
            comp = get_component(name)
            if comp and comp.field in _COMPONENT_FIELD_KEY:
                out[_COMPONENT_FIELD_KEY[comp.field]].add(comp.class_name)
                # Komponent moze BYC zespolem, nie uzywajac klasy VotingClassifier: zmierzone na
                # mfeat-fourier, gdzie agent usrednial prawdopodobienstwa recznie w klasie
                # WeightedVotingV2. Sygnalem jest liczba roznych modeli skladowych w kodzie
                # komponentu (>= 2) albo wprost klasa zespolu/kalibracji.
                kod = comp.code or ""
                skladowe = set(re.findall(COST_PATTERNS["model"], kod))
                if re.search(COST_PATTERNS["zespol"], kod) or len(skladowe) >= 2:
                    out["zespol"].add(comp.class_name)
                if re.search(COST_PATTERNS["decyzja"], kod):
                    out["decyzja"].add(comp.class_name)
    return out


def _normalize(tekst: str) -> str:
    """Usuwa komentarze i białe znaki, żeby porównanie ignorowało kosmetykę."""
    bez_kom = re.sub(r"#.*", "", tekst or "")
    return re.sub(r"\s+", "", bez_kom)


def element_signature(kod: str, element: str) -> str:
    """Znormalizowany podpis DEFINICJI elementu, nie tylko zbioru nazw klas.

    Powod: tryb "pojawia_sie" byl zaimplementowany jako "pojawila sie NOWA nazwa klasy"
    (rozniica zbiorow). Gdy lider ma juz StackingClassifier, zadna zmiana skladu zespolu -
    inni czlonkowie, inne wagi, inny meta-model - nie przechodzila, bo zbior nazw sie nie
    zmienial. Zmierzone na przebiegu 20260926_200345 (vehicle, T=25): akcja 'ensemble'
    zostala odrzucona 21 razy, a KAZDA z 22 odrzuconych generacji zawierala prawdziwy zespol.
    To byl falszywy negatyw sedziego, ktory zawyzal nasza wlasna miare awarii wykonawcy.

    Podpis sklada sie z: nazw klas elementu, zbioru modeli (bo sklad zespolu to modele)
    oraz znormalizowanych linii, w ktorych element wystepuje (bo tam siedza parametry).
    """
    wzor = COST_PATTERNS.get(element)
    if not wzor:
        return ""
    linie = [l for l in (kod or "").splitlines() if re.search(wzor, l)]
    e = components(kod)
    return "|".join([",".join(sorted(e.get(element) or [])),
                     ",".join(sorted(e.get("model") or [])),
                     _normalize("\n".join(linie))])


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


# Strategia -> pole odcisku konfiguracji, ktore zmienia. HYPERPARAMETERS nie ma listy
# skonczonej, wiec nigdy nie jest "wyczerpane".
STRATEGY_FIELD = {
    "decision_rule": "decyzja",
    "ensemble": "zespol",
    "scaling_method": "skaler",
    "class_balancing": "sampler",
    "feature_selection": "selekcja",
    "encoding_method": "koder",
    "ALGORITHM_SELECTION": "model",
}

# Ile ROZNYCH wartosci pola trzeba wyprobowac, zeby uznac strategie za wyczerpana.
# Wyczerpanie ma sens TYLKO dla pol o malej, skonczonej przestrzeni: nie ma po co prosic
# o piaty skaler, gdy jest ich piec. Dla pol o przestrzeni nieograniczonej (sklad zespolu,
# model z calego ekosystemu, prog decyzyjny) wyczerpanie jest bledem - None wylacza regule.
#
# Zmierzone na przebiegu 20260926_181734 (vehicle, T=25): progi skalibrowane dla T=10
# udusily pule. Od 12. wywolania sterownika do konca - czyli przez 14 z 25 iteracji -
# zostaly TRZY akcje, a wsrod zablokowanych byla 'ensemble', czyli akcja o najwyzszym
# E[r+] = 0,455. Iteracje 21-25 to same HYPERPARAMETERS, bo nie bylo z czego wybierac.
# Rekord 0,7742 wobec 0,8366 z wczesniejszych przebiegow na tym zbiorze.
EXHAUSTION_THRESHOLD = {"skaler": 5, "sampler": 4, "selekcja": 4, "koder": 3,
                        "model": None,      # portfel otwarty: caly ekosystem, nie szesc klas
                        "zespol": None,     # sklad, wagi, voting/stacking - kombinatorycznie duze
                        "decyzja": 8}       # progi i priory klas: ciagle, wiec prog wysoki


def tried_values(trial_log: list | None, field: str) -> set[str]:
    """Wartosci danego pola wyprobowane w tym przebiegu (z odciskow w dzienniku prob)."""
    out = set()
    for entry in trial_log or []:
        fp = entry.get("fingerprint") or ""
        for part in fp.split("|"):
            name, _, value = part.partition(":")
            if name == field:
                out.add(value or "brak")
    return out


def exhausted_reason(strategia: str, trial_log: list | None) -> str | None:
    """Powod blokady, gdy strategia nie ma juz czego zmieniac.

    Zmierzone: 43-66% iteracji odtwarzalo wynik juz widziany, m.in. dlatego, ze sterownik
    wybieral 'zmien skalowanie' po raz piaty, gdy wszystkie skalery byly juz sprawdzone.
    Generator dostawal wtedy polecenie niespelnialne obok listy 'nie powtarzaj' - i lamal
    to drugie.
    """
    field = STRATEGY_FIELD.get(strategia)
    if not field:
        return None
    prog = EXHAUSTION_THRESHOLD.get(field, 4)
    if prog is None:                 # pole o przestrzeni nieograniczonej - nie wyczerpuje sie
        return None
    seen = tried_values(trial_log, field)
    if len(seen) >= prog:
        return f"wyczerpane: sprawdzono juz {len(seen)} wartosci pola {field}"
    return None


# Po tylu WYKONANYCH probach bez zadnej wartosci pola uznajemy akcje za pusta. Liczymy tylko
# proby, ktore sie wykonaly i dostaly wynik: gdy kod padl, nie dowiedzielismy sie niczego
# o wykonalnosci akcji, a jedynie o wykonawcy. Mieszanie tych dwoch rzeczy jest doklanie tym
# bledem, przed ktorym ostrzega §3 (bandyta z niedoskonalym wykonawca) - i popelnilem go
# w pierwszej wersji: na przebiegu 20260926_181734 'decision_rule' zostalo uznane za
# niewykonalne po dwoch probach, z ktorych zadna nie dala wyniku.
INFEASIBLE_AFTER = 3


def infeasible_reason(strategia: str, trial_log: list | None) -> str | None:
    """Powod blokady wyuczony z dziennika: pole akcji ani razu nie przyjelo wartosci.

    Test deklaratywny (blocking_reason) pyta o wlasnosc ZBIORU - "czy sa kolumny
    kategoryczne" - i zawodzi otwarciem, gdy metacechy brak. Ten pyta o OSIAGALNOSC:
    akcja, ktorej pole nie moze sie zmienic, jest z definicji pusta, niezaleznie od tego,
    czy przewidzielismy jej przypadek.

    Zmierzone: encoding_method dostalo 25 pociagniec na mfeat-morphological (15), steel (7)
    i cmc (3) - pliki z zerem kolumn tekstowych wsrod cech - i kazde dalo nagrode dokladnie
    0,000 przy odchyleniu 0,000. To ~3% budzetu na akcji, o ktorej dalo sie z gory orzec,
    ze nic nie zmieni.
    """
    pola = STRICT_ALLOWED.get(strategia) or set()
    if not pola:                       # HYPERPARAMETERS zmienia wartosci, nie zestaw klas
        return None
    wykonane = [e for e in (trial_log or [])
                if e.get("strategy") == strategia and e.get("accuracy") is not None]
    if len(wykonane) < INFEASIBLE_AFTER:
        return None
    for field in pola:
        if tried_values(trial_log, field) - {"brak", ""}:
            return None                # pole kiedykolwiek przyjelo wartosc - wykonalna
    return (f"niewykonalna: {len(wykonane)} wykonanych prob, a pole "
            f"{'/'.join(sorted(pola))} ani razu nie przyjelo wartosci")


# Tryby maski. 'full' - wszystkie trzy testy (zachowanie dotychczasowe).
# 'feasibility_only' - tylko test deklaratywny; tryb badan zbieznosci, bo reguly wyuczone
# z dziennika lamaly (Z1): na 1375 decyzjach wyczerpanie zablokowalo 'ensemble' 64 razy,
# a niewykonalnosc uznala 'decision_rule' za pusta 29 razy przez slepa plame kontraktu
# (docs/czytaj/14_teoria_zbieznosci.md §10 pkt 6). 'off' - bez maski, A(D) = cala pula.
MASK_MODES = ("full", "feasibility_only", "off")


def available_strategies(wszystkie: list[str], dataset_meta: dict | None, kod: str | None,
                       kolumny_tekstowe: int | None = None,
                       trial_log: list | None = None,
                       mask: str = "full") -> tuple[list[str], dict[str, str]]:
    """Dzieli pulę strategii na dopuszczone i zablokowane (z powodami).

    Trzy niezależne testy: deklaratywny (własność zbioru), wyczerpania (wszystkie wartości
    pola sprawdzone) i niewykonalności (pole nigdy nie przyjęło wartości). Które z nich
    działają, wybiera `mask` (patrz MASK_MODES).

    Gdyby warunki odrzuciły wszystko, zwracamy pełną pulę — lepiej wybrać cokolwiek
    niż zatrzymać pętlę.
    """
    if mask not in MASK_MODES:
        raise ValueError(f"Nieznany tryb maski '{mask}'. Dostępne: {MASK_MODES}")
    if mask == "off":
        return list(wszystkie), {}
    z_dziennika = mask == "full"
    blokady = {}
    dozwolone = []
    for s in wszystkie:
        powod = (blocking_reason(s, dataset_meta, kod, kolumny_tekstowe)
                 or (z_dziennika and exhausted_reason(s, trial_log))
                 or (z_dziennika and infeasible_reason(s, trial_log)))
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
    "derived_features":    ("cechy", "pojawia_sie"),
    "decision_rule":       ("decyzja", "pojawia_sie"),
    "ensemble":            ("zespol", "pojawia_sie"),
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
    "HYPERPARAMETERS": ["RandomizedSearchCV wokół pipeline'u przypisanego do model (strojenie w foldzie)",
                        "inne 2-3 najważniejsze hiperparametry", "szersze zakresy"],
    "derived_features": ["iloraz lub iloczyn dwóch kolumn, które razem mają sens dziedzinowy",
                         "cecha binarna z progu na kolumnie o skośnym rozkładzie",
                         "różnica dwóch kolumn tej samej skali"],
    "ensemble": ["soft VotingClassifier z dwóch różnych rodzin (drzewa + SVC/LogReg) z wagami",
                 "StackingClassifier z regularyzowaną regresją logistyczną jako meta-modelem"],
    "decision_rule": ["wagi prawdopodobieństw klas dobrane na predykcjach OOF wewnątrz foldu",
                      "CalibratedClassifierCV wokół pipeline'u",
                      "własna klasa-wrapper (BaseEstimator) z fit/predict_proba/predict"],
}


# Kontrakt ścisły: zmienia się TYLKO pole żądanej akcji (plus pola, które z natury jej
# towarzyszą). Zmierzone na vehicle (it6): pod ALGORITHM_SELECTION weszły też dwie cechy
# pochodne i nagroda +0,35 poszła na jedno konto za dwie zmiany - posterior akcji przestaje
# byc jej wlasnoscia. Ze scislym kontraktem kazda obserwacja to pomiar jednego czynnika.
TRACKED_FIELDS = ("model", "skaler", "koder", "sampler", "selekcja", "cechy", "decyzja", "zespol")
STRICT_ALLOWED = {
    "ALGORITHM_SELECTION": {"model"},            # nowy model ma nowe parametry (hp osobno)
    "ensemble":            {"zespol", "model"},   # zespol z natury zmienia zestaw modeli
    "decision_rule":       {"decyzja"},
    "derived_features":    {"cechy"},
    "scaling_method":      {"skaler"},
    "class_balancing":     {"sampler"},
    "feature_selection":   {"selekcja"},
    "encoding_method":     {"koder"},
    "HYPERPARAMETERS":     set(),                 # zmiana wartosci, zaden zestaw klas
}


# Pole odcisku -> akcja, ktorej zmiana tego pola jest wykonaniem. Wspolne dla logu zgodnosci
# w przebiegu (mlagents/control/compliance_log.py) i analizy (analysis/compliance.py).
FIELD_TO_STRATEGY = {"skaler": "scaling_method", "sampler": "class_balancing", "selekcja": "feature_selection",
                     "koder": "encoding_method", "model": "ALGORITHM_SELECTION", "cechy": "derived_features",
                     "decyzja": "decision_rule", "zespol": "ensemble"}


def executed_actions(before: str, after: str) -> set[str]:
    """Akcje faktycznie wykonane miedzy kodem `before` (lider) a `after`."""
    cb, ca = components(before), components(after)
    out = set()
    for field, strat in FIELD_TO_STRATEGY.items():
        if cb.get(field, set()) != ca.get(field, set()):
            out.add(strat)
    hp_b = _normalize(extract_section_body(before, "HYPERPARAMETERS") + extract_section_body(before, "ALGORITHM_SELECTION"))
    hp_a = _normalize(extract_section_body(after, "HYPERPARAMETERS") + extract_section_body(after, "ALGORITHM_SELECTION"))
    if hp_b != hp_a and cb.get("model") == ca.get("model") and "ensemble" not in out and "decision_rule" not in out:
        out.add("HYPERPARAMETERS")
    return out


def changed_fields(kod_przed: str | None, kod_po: str) -> set[str]:
    """Pola odcisku, ktore roznia sie miedzy dwoma kodami."""
    if not kod_przed:
        return set()
    cb, ca = components(kod_przed), components(kod_po)
    return {f for f in TRACKED_FIELDS if cb.get(f, set()) != ca.get(f, set())}


def check_contract(strategia: str, kod_przed: str | None, kod_po: str,
                   strict: bool = False) -> tuple[bool, str]:
    """Czy żądana strategia znalazła odzwierciedlenie w kodzie.

    strict=True: dodatkowo zadne inne sledzone pole nie moglo sie zmienic."""
    ok, powod = _check_requested(strategia, kod_przed, kod_po)
    if not ok or not strict or strategia not in STRICT_ALLOWED:
        return ok, powod
    extra = changed_fields(kod_przed, kod_po) - STRICT_ALLOWED[strategia]
    if extra:
        return False, (f"strategia '{strategia}' zostala wykonana, ale zmienily sie TAKZE pola "
                       f"{sorted(extra)} - w tej iteracji wolno zmienic wylacznie {sorted(STRICT_ALLOWED[strategia]) or 'wartosci parametrow'}; "
                       f"inne pomysly zanotuj w commit, wroca gdy sterownik je wybierze")
    return True, ""


def _check_requested(strategia: str, kod_przed: str | None, kod_po: str) -> tuple[bool, str]:
    if strategia not in CONTRACT:
        return True, ""
    element, tryb = CONTRACT[strategia]
    po = components(kod_po)[element]
    przed = components(kod_przed)[element] if kod_przed else set()

    # HYPERPARAMETERS: reczna zmiana wartosci w sekcji tez jest ta akcja. Zmierzone na steel:
    # generator z narzedziami zmienil 4 wartosci HistGB (+0,003), a kontrakt zadal Optuny.
    if strategia == "HYPERPARAMETERS" and kod_przed:
        hp_przed = _normalize(extract_section_body(kod_przed, "HYPERPARAMETERS"))
        hp_po = _normalize(extract_section_body(kod_po, "HYPERPARAMETERS"))
        alg_przed = _normalize(extract_section_body(kod_przed, "ALGORITHM_SELECTION"))
        alg_po = _normalize(extract_section_body(kod_po, "ALGORITHM_SELECTION"))
        if (hp_przed != hp_po or alg_przed != alg_po) and components(kod_po)["model"] == components(kod_przed)["model"]:
            return True, ""

    if tryb == "pojawia_sie":
        if po - przed:
            return True, ""
        # Element juz byl u lidera: akcja jest zrealizowana, gdy zmienila sie jego DEFINICJA
        # (sklad zespolu, parametry selektora, prog decyzyjny). Bez tego akcja staje sie
        # niespelnialna w chwili, gdy raz zostala wykonana - a sterownik slusznie wraca do
        # najlepszej akcji, wiec przy dluzszym budzecie uderza w sciane.
        if po and kod_przed:
            if element_signature(kod_po, element) != element_signature(kod_przed, element):
                return True, ""
            return False, (f"strategia '{strategia}' nie zmieniła elementu typu '{element}' "
                           f"— zestaw i definicja bez zmian ({sorted(po)})")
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
    "class_balancing": "HYPERPARAMETERS",      # krok Pipeline'u, nie operacja na calym X
    "feature_selection": "HYPERPARAMETERS",      # krok Pipeline'u, nie operacja na calym X
    "encoding_method": "FEATURE_ENGINEERING",
    "scaling_method": "HYPERPARAMETERS",      # krok Pipeline'u, nie operacja na calym X
    "ALGORITHM_SELECTION": "ALGORITHM_SELECTION",
    "HYPERPARAMETERS": "HYPERPARAMETERS",
    "derived_features": "FEATURE_ENGINEERING",
    "decision_rule": "ALGORITHM_SELECTION",
    "ensemble": "ALGORITHM_SELECTION",
}


# Wartosci do wyboru dla kazdego pola - te same, co rdzen przestrzeni surogata.
FIELD_OPTIONS = {
    "skaler":   ["StandardScaler", "MinMaxScaler", "RobustScaler", "PowerTransformer", "brak"],
    "sampler":  ["SMOTE", "RandomUnderSampler", "class_weight", "brak"],
    "selekcja": ["VarianceThreshold", "SelectKBest", "PCA", "brak"],
    "model":    ["LogisticRegression", "SVC", "KNeighborsClassifier",
                 "RandomForestClassifier", "ExtraTreesClassifier", "HistGradientBoostingClassifier"],
    "koder":    ["OneHotEncoder", "OrdinalEncoder", "TargetEncoder"],
}


def decision_context(state, open_list: bool = False) -> str:
    """Kontekst decyzji dla agenta, ktory USTALA plan przetwarzania.

    Zmierzone w audycie: feature_agent decydowal o skalerze, kodowaniu, balansowaniu
    i selekcji, nie widzac ani jednej wyprobowanej konfiguracji. Przy temperature=0
    ten sam profil danych i ten sam change_focus dawaly ten sam plan, a generator
    dostawal go obok listy 'nie powtarzaj' - 43-66% iteracji odtwarzalo wynik juz
    widziany.

    Tu zamiast prosby jest ZAWEZONY ZBIOR: pole, o ktorym agent decyduje, przychodzi
    z wykreslonymi wartosciami juz zbadanymi. Powtorka staje sie niemozliwa, nie tylko
    odradzana. Gdy nic nie zostalo, agent dostaje to wprost.
    """
    log = [e for e in (state.get("trial_log") or []) if e.get("accuracy") is not None]
    lines = []
    if log:
        lines.append("\nMEASURED SO FAR IN THIS RUN (best first):")
        for e in sorted(log, key=lambda x: -x["accuracy"])[:8]:
            czyt = ", ".join(v for part in (e.get("fingerprint") or "").split("|")
                             for k, _, v in [part.partition(":")] if v and k != "hp")
            std = f"  fold spread {e['fold_std']:.3f}" if e.get("fold_std") else ""
            lines.append(f"  {e['accuracy']:.4f}  {czyt}{std}")

    focus = state.get("change_focus")
    field = STRATEGY_FIELD.get(focus or "")
    if field:
        seen = tried_values(state.get("trial_log"), field)
        options = FIELD_OPTIONS.get(field, [])
        left = [o for o in options if o not in seen]
        lines.append(f"\nFIELD UNDER CHANGE: {focus}")
        lines.append(f"  already tried (DO NOT choose again): {', '.join(sorted(seen)) or 'none'}")
        if not options:
            # pole otwarte (decyzja, zespol): nie ma listy stockowej, wiec nie ma czego wyczerpac
            lines.append("  open field: no stock list - the change must be something NEW, not one of the "
                         "values already tried above")
        elif left and open_list:
            lines.append(f"  stock options not yet tried: {', '.join(left)} - or a component of your own "
                         f"(define_component), if the measurements call for something none of them does")
        elif left:
            lines.append(f"  choose from: {', '.join(left)}")
        else:
            lines.append("  ALL listed options are exhausted. Either propose something outside "
                         "the list with a concrete justification, or state that this field "
                         "has nothing left to try.")
    return ("\n".join(lines) + "\n") if lines else ""
