"""Detektor wykonanych akcji na drzewie składni (AST), następca regexów z `strategy_contract.executed_actions`.

Po co: weryfikacja na prawdziwych diffach (docs/worldcist/architektura_ifac_vs_teraz.md, część 4) pokazała, że regexy
mylą się w około połowie przypadków „akcji nie wykonano”. Przyczyny i odpowiedź tutaj:

- nazwy klas liczone w całym pliku, także w importach  → liczymy tylko klasy faktycznie TWORZONE (wywołania);
- model wewnątrz selektora liczony jako nowy algorytm   → każde wywołanie ma ROLĘ wynikającą z tego, w czym siedzi
  (selektor, sampler, zespół, model końcowy), także przez zmienną (`et = ExtraTrees(); SelectFromModel(et)`);
- brak CatBoost i innych                                 → model to każda klasa kończąca się na Classifier oraz lista;
- zmiana składu istniejącego zespołu niewidoczna         → porównujemy członków zespołu, nie tylko klasę opakowania;
- RandomizedSearchCV nieprzypisany do strojenia          → wyszukiwarki i przestrzeń parametrów należą do strojenia;
- reguła decyzyjna jako własna klasa                     → własne klasy rozpoznajemy po treści (progi, wagi, argmax);
- zmiana parametrów tej samej klasy niewidoczna          → podpis składnika to klasa + znormalizowane argumenty.

Bez wywołań LLM. Gdy kodu nie da się sparsować, zwracamy None (wywołujący decyduje o rezerwie).
"""
import ast
import hashlib
import re
from collections import defaultdict

SCALERS = {"StandardScaler", "MinMaxScaler", "RobustScaler", "MaxAbsScaler", "Normalizer", "PowerTransformer",
           "QuantileTransformer"}
ENCODERS = {"OneHotEncoder", "OrdinalEncoder", "TargetEncoder", "BinaryEncoder", "CountEncoder", "HashingEncoder",
            "LeaveOneOutEncoder", "WOEEncoder", "CatBoostEncoder", "get_dummies"}
SAMPLERS = {"SMOTE", "SMOTENC", "SMOTEN", "ADASYN", "BorderlineSMOTE", "SVMSMOTE", "KMeansSMOTE", "RandomOverSampler",
            "RandomUnderSampler", "NearMiss", "TomekLinks", "SMOTETomek", "SMOTEENN", "EditedNearestNeighbours",
            "compute_sample_weight", "compute_class_weight"}
SELECTORS = {"SelectKBest", "SelectPercentile", "RFE", "RFECV", "VarianceThreshold", "SelectFromModel",
             "SequentialFeatureSelector", "PCA", "TruncatedSVD", "GenericUnivariateSelect", "SelectFpr", "SelectFdr",
             "SelectFwe", "BorutaPy"}
TUNERS = {"GridSearchCV", "RandomizedSearchCV", "HalvingGridSearchCV", "HalvingRandomSearchCV", "BayesSearchCV",
          "create_study"}
ENSEMBLES = {"VotingClassifier", "StackingClassifier", "BaggingClassifier"}
DECISIONS = {"CalibratedClassifierCV", "TunedThresholdClassifierCV", "FixedThresholdClassifier"}
# opakowania, które nie są składnikiem same w sobie: przepuszczają rolę do środka
TRANSPARENT = {"Pipeline", "make_pipeline", "ImbPipeline", "ColumnTransformer", "make_column_transformer",
               "FeatureUnion", "OneVsRestClassifier", "OneVsOneClassifier", "MultiOutputClassifier",
               "TransformedTargetRegressor"}
EXTRA_MODELS = {"SVC", "NuSVC", "LinearSVC", "LogisticRegression", "LogisticRegressionCV", "GaussianNB", "BernoulliNB",
                "MultinomialNB", "ComplementNB", "CategoricalNB", "LinearDiscriminantAnalysis",
                "QuadraticDiscriminantAnalysis", "RidgeClassifier", "Perceptron"}
# argumenty, które nie zmieniają modelu (losowość, równoległość, gadatliwość)
IGNORED_KWARGS = {"random_state", "n_jobs", "verbose", "verbosity", "silent", "thread_count", "seed", "random_seed",
                  "logging_level", "allow_writing_files", "use_label_encoder", "nthread"}
# argumenty balansowania klas w modelach: zmiana należy do class_balancing, nie do strojenia
BALANCING_KWARGS = {"class_weight", "scale_pos_weight", "auto_class_weights", "is_unbalance", "class_weights",
                    "sample_weight"}
ESTIMATOR_BASES = {"BaseEstimator", "ClassifierMixin", "TransformerMixin"}


def _callee(node: ast.Call) -> str:
    f = node.func
    return f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else ""


def _norm(node) -> str:
    """Znormalizowany tekst węzła (bez komentarzy i formatowania)."""
    try:
        return ast.unparse(node)
    except Exception:          # pragma: no cover - bardzo stare węzły
        return ast.dump(node)


def _kw_sig(node: ast.Call, drop=IGNORED_KWARGS) -> str:
    """Podpis argumentów wywołania: pozycyjne bez estymatorów i nazwane bez nieistotnych, posortowane."""
    pos = [_norm(a) for a in node.args if not (isinstance(a, ast.Call) or isinstance(a, ast.Name))]
    kws = sorted(f"{k.arg}={_norm(k.value)}" for k in node.keywords
                 if k.arg and k.arg not in drop and not isinstance(k.value, (ast.Call, ast.List, ast.Name)))
    return ",".join(pos + kws)


class _Profile:
    """Składniki potoku wyciągnięte z jednego skryptu."""

    def __init__(self):
        self.parts = defaultdict(set)      # pole -> zbiór podpisów
        self.classes = defaultdict(set)    # pole -> zbiór nazw klas
        self.custom = {}                   # nazwa własnej klasy -> (rodzaj, znormalizowane źródło)


def _custom_kind(cls: ast.ClassDef) -> str | None:
    """Rodzaj własnej klasy: po bazach sklearn albo, bez baz, po metodach fit/transform/predict i po nazwie."""
    bases = {b.id if isinstance(b, ast.Name) else b.attr if isinstance(b, ast.Attribute) else "" for b in cls.bases}
    methods = {f.name for f in cls.body if isinstance(f, ast.FunctionDef)}
    if not bases & ESTIMATOR_BASES and not ({"fit", "transform"} <= methods or {"fit", "predict"} <= methods):
        return None
    for cat, names in (("encoder", ENCODERS), ("scaler", SCALERS), ("selector", SELECTORS), ("sampler", SAMPLERS)):
        if cls.name in names or re.search({"encoder": r"Encod", "scaler": r"Scal", "selector": r"Select",
                                           "sampler": r"Sampl|SMOTE"}[cat], cls.name):
            return cat
    src = _norm(cls)
    init = next((f for f in cls.body if isinstance(f, ast.FunctionDef) and f.name == "__init__"), None)
    params = {a.arg for a in init.args.args} if init else set()
    if params & {"estimators", "models", "base_models", "classifiers"} or re.search(r"Vot|Ensembl|Stack|Blend", cls.name):
        return "ensemble"
    if "TransformerMixin" in bases or ("transform" in methods and "predict" not in methods):
        return "transformer"
    if "predict_proba" in src and re.search(r"threshold|argmax|weights?_|>=|cross_val_predict", src):
        return "decision"
    return "model"


def _category(name: str, prof: _Profile) -> str | None:
    if name in prof.custom:
        return prof.custom[name][0]
    for cat, names in (("scaler", SCALERS), ("encoder", ENCODERS), ("sampler", SAMPLERS), ("selector", SELECTORS),
                       ("tuner", TUNERS), ("ensemble", ENSEMBLES), ("decision", DECISIONS),
                       ("transparent", TRANSPARENT)):
        if name in names:
            return cat
    if name in EXTRA_MODELS or name.endswith("Classifier"):
        return "model"
    return None


def profile(code: str) -> _Profile | None:
    """Profil skryptu albo None, gdy kod się nie parsuje."""
    try:
        tree = ast.parse(code or "")
    except SyntaxError:
        return None
    prof = _Profile()
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            kind = _custom_kind(node)
            if kind:
                prof.custom[node.name] = (kind, _norm(node))
    # zmienna -> wywołanie przypisane na poziomie skryptu (żeby rola szła też przez nazwy)
    assigned = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    assigned[t.id] = node.value
    role_of = {}           # id(wywołanie) -> rola nadana przez otoczenie

    def mark(node, role, seen):
        """Nadaje rolę wywołaniom wewnątrz węzła, także przez zmienne."""
        if isinstance(node, ast.Name) and node.id in assigned and node.id not in seen:
            seen.add(node.id)
            mark(assigned[node.id], role, seen)
            return
        if isinstance(node, ast.Call):
            cat = _category(_callee(node), prof)
            if cat in ("model", "ensemble", "decision", "scaler", "encoder", "selector", "sampler") \
                    and id(node) not in role_of:
                role_of[id(node)] = role
            inner = {"selector": "in_selector", "sampler": "in_sampler", "ensemble": "member"}.get(cat, role)
            if cat == "decision":
                inner = role                       # kalibracja opakowuje model końcowy
            for child in list(node.args) + [k.value for k in node.keywords]:
                mark(child, inner, seen)
            return
        for child in ast.iter_child_nodes(node):
            mark(child, role, seen)

    # najpierw role z kontekstu: wszystko, co siedzi w selektorze/samplerze/zespole
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            cat = _category(_callee(node), prof)
            inner = {"selector": "in_selector", "sampler": "in_sampler", "ensemble": "member"}.get(cat)
            if inner:
                for child in list(node.args) + [k.value for k in node.keywords]:
                    mark(child, inner, set())

    # wywołania wewnątrz własnych klas: ich treść jest już w podpisie klasy, nie liczymy ich osobno
    inside_custom = {id(n) for c in ast.walk(tree) if isinstance(c, ast.ClassDef) and c.name in prof.custom
                     for n in ast.walk(c)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and id(node) not in inside_custom:
            name = _callee(node)
            cat = _category(name, prof)
            role = role_of.get(id(node), "final")
            custom_src = prof.custom.get(name, (None, ""))[1]
            sig = f"{name}({_kw_sig(node)})" + (f"#{hashlib.md5(custom_src.encode()).hexdigest()[:10]}" if custom_src else "")
            if cat == "model" and role == "final":
                prof.classes["model"].add(name)
                prof.parts["model_params"].add(f"{name}({_kw_sig(node, IGNORED_KWARGS | BALANCING_KWARGS)})")
            elif cat == "model" and role == "member":
                prof.classes["member"].add(name)
                prof.parts["member_params"].add(sig)
            elif cat == "model" and role in ("in_selector", "in_sampler"):
                prof.parts["selector" if role == "in_selector" else "sampler"].add(sig)
            elif cat in ("scaler", "encoder", "sampler", "selector", "ensemble", "decision", "transformer"):
                prof.classes[cat].add(name)
                prof.parts[cat].add(sig)
            elif cat == "tuner":
                prof.classes["tuner"].add(name)
                prof.parts["tuner"].add(sig)
            if cat in ("model", "ensemble", "decision") or name in TUNERS:
                for k in node.keywords:
                    if k.arg in BALANCING_KWARGS:
                        prof.parts["sampler"].add(f"{k.arg}={_norm(k.value)}")
            # X.drop(columns=[...]) / drop([...], axis=1): selekcja cech
            if name == "drop":
                cols = [_norm(k.value) for k in node.keywords if k.arg == "columns"] + \
                       [_norm(a) for a in node.args if isinstance(a, (ast.List, ast.Constant))]
                if cols:
                    prof.parts["drop"].update(cols)
            if name == "assign" and isinstance(node.func, ast.Attribute):
                for k in node.keywords:
                    prof.parts["derived"].add(f"{k.arg}={_norm(k.value)}")
        # przestrzeń przeszukiwania parametrów: słownik z kluczami 'krok__param' albo przypisany do *param*
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Dict):
            names = [t.id for t in node.targets if isinstance(t, ast.Name)]
            keys = [k.value for k in node.value.keys if isinstance(k, ast.Constant) and isinstance(k.value, str)]
            if any("param" in n.lower() or "grid" in n.lower() or "space" in n.lower() for n in names) \
                    or any("__" in k for k in keys):
                prof.parts["tuner"].add(_norm(node.value))
        # X['nowa'] = wyrażenie: cecha pochodna, chyba że to przekształcenie tej samej kolumny
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name) and t.value.id.startswith("X") \
                        and isinstance(t.slice, ast.Constant) and isinstance(t.slice.value, str):
                    col = t.slice.value
                    rhs = _norm(node.value)
                    same = re.search(rf"\[\s*['\"]{re.escape(col)}['\"]\s*\]", rhs)
                    prof.parts["derived" if not same else "col_transform"].add(f"{col}={rhs}")
        if isinstance(node, ast.Delete):
            prof.parts["drop"].update(_norm(t) for t in node.targets)
    if "optuna" in (code or ""):
        prof.classes["tuner"].add("optuna")
    return prof


def detect_actions(before: str, after: str) -> set[str] | None:
    """Akcje wykonane między kodem lidera (`before`) a nowym kodem. None, gdy któregoś nie da się sparsować."""
    b, a = profile(before), profile(after)
    if b is None or a is None:
        return None
    out = set()
    diff = lambda field: b.parts.get(field, set()) != a.parts.get(field, set())
    cdiff = lambda field: b.classes.get(field, set()) != a.classes.get(field, set())
    if cdiff("scaler") or diff("scaler"):
        out.add("scaling_method")
    if cdiff("encoder") or diff("encoder"):
        out.add("encoding_method")
    if cdiff("sampler") or diff("sampler"):
        out.add("class_balancing")
    if cdiff("selector") or diff("selector") or diff("drop"):
        out.add("feature_selection")
    # nowe kolumny, przekształcenia istniejących kolumn i własne transformatory: inżynieria cech
    if diff("derived") or diff("col_transform") or cdiff("transformer") or diff("transformer"):
        out.add("derived_features")
    if cdiff("decision") or diff("decision"):
        out.add("decision_rule")
    had_ens, has_ens = bool(b.classes.get("ensemble")), bool(a.classes.get("ensemble"))
    if had_ens != has_ens or (has_ens and (cdiff("ensemble") or diff("ensemble") or cdiff("member"))):
        out.add("ensemble")
    if had_ens == has_ens and not has_ens and cdiff("model"):
        out.add("ALGORITHM_SELECTION")
    same_models = not cdiff("model") and not cdiff("member")
    # ten sam zestaw modeli (i członków zespołu), a zmienione parametry albo przeszukiwanie: strojenie
    if same_models and (diff("model_params") or diff("member_params") or cdiff("tuner") or diff("tuner")):
        out.add("HYPERPARAMETERS")
    return out
