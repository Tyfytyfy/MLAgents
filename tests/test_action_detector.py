"""Detektor akcji na AST: przypadki, w których regexy się myliły (par_automation/weryfikacja_akcji_probka.md)."""
from mlagents.control.action_detector import detect_actions

BASE = """
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from xgboost import XGBClassifier
pre = Pipeline([('scaler', StandardScaler()), ('enc', OneHotEncoder(handle_unknown='ignore'))])
model = Pipeline([('pre', pre), ('classifier', XGBClassifier(max_depth=5, n_estimators=200, random_state=42))])
"""


def act(after, before=BASE):
    return detect_actions(before, after)


def test_identical_code_is_nothing():
    assert act(BASE) == set()


def test_imports_only_is_nothing():
    # próbka nr 28 i 16: sam import klas nie jest zmianą potoku
    assert act("from sklearn.ensemble import RandomForestClassifier, StackingClassifier\n" + BASE) == set()


def test_catboost_is_algorithm_change():
    # próbka nr 19 i 23: CatBoost nie był na liście modeli
    after = BASE.replace("XGBClassifier(max_depth=5, n_estimators=200, random_state=42)",
                         "CatBoostClassifier(depth=6, iterations=500)")
    assert act(after) == {"ALGORITHM_SELECTION"}


def test_model_inside_selector_is_not_algorithm():
    # próbka nr 8, 10, 11: ExtraTrees w SelectFromModel to selekcja cech, nie nowy model
    after = BASE.replace("('classifier',", "('sel', SelectFromModel(ExtraTreesClassifier(random_state=42))), ('classifier',")
    assert act(after) == {"feature_selection"}


def test_model_inside_selector_through_variable():
    after = "et = ExtraTreesClassifier()\nsel = SelectFromModel(et)\n" + \
            BASE.replace("('classifier',", "('sel', sel), ('classifier',")
    assert act(after) == {"feature_selection"}


def test_new_member_in_existing_stacking_is_ensemble():
    # próbka nr 17: nowy członek istniejącego StackingClassifier
    before = "model = StackingClassifier(estimators=[('rf', RandomForestClassifier()), ('lr', LogisticRegression())])"
    after = "model = StackingClassifier(estimators=[('rf', RandomForestClassifier()), " \
            "('hgb', HistGradientBoostingClassifier()), ('lr', LogisticRegression())])"
    assert act(after, before) == {"ensemble"}


def test_member_params_only_is_tuning():
    before = "model = VotingClassifier(estimators=[('rf', RandomForestClassifier(n_estimators=100)), ('lr', LogisticRegression())])"
    after = before.replace("n_estimators=100", "n_estimators=300")
    assert act(after, before) == {"HYPERPARAMETERS"}


def test_random_search_is_tuning():
    # próbka nr 16 i 0: RandomizedSearchCV wokół tego samego modelu
    after = BASE.replace("model = Pipeline(", "base = Pipeline(") + \
        "param_distributions = {'classifier__max_depth': [3, 5, 7]}\n" \
        "model = RandomizedSearchCV(base, param_distributions=param_distributions, n_iter=20)\n"
    assert act(after) == {"HYPERPARAMETERS"}


def test_param_change_same_model_is_tuning():
    assert act(BASE.replace("max_depth=5", "max_depth=8")) == {"HYPERPARAMETERS"}


def test_random_state_change_is_nothing():
    assert act(BASE.replace("random_state=42", "random_state=7")) == set()


def test_custom_threshold_wrapper_is_decision_rule():
    # próbka nr 21: własne opakowanie z progami, bez znanych klas sklearn
    after = '''
class Wrapper(BaseEstimator, ClassifierMixin):
    def __init__(self, estimator=None):
        self.estimator = estimator
    def fit(self, X, y):
        proba = cross_val_predict(self.estimator, X, y, cv=3, method="predict_proba")
        self.threshold_ = 0.4
        return self
    def predict(self, X):
        return (self.estimator.predict_proba(X)[:, 1] >= self.threshold_).astype(int)
''' + BASE.replace("('classifier', XGBClassifier(max_depth=5, n_estimators=200, random_state=42))",
                   "('classifier', Wrapper(estimator=XGBClassifier(max_depth=5, n_estimators=200, random_state=42)))")
    assert act(after) == {"decision_rule"}


def test_encoder_param_change_is_encoding():
    # próbka nr 26: ten sam OneHotEncoder, inny parametr
    assert act(BASE.replace("handle_unknown='ignore'", "handle_unknown='ignore', max_categories=10")) == {"encoding_method"}


def test_scaler_swap_is_scaling():
    assert act(BASE.replace("StandardScaler()", "RobustScaler()")) == {"scaling_method"}


def test_derived_feature():
    after = "X['ratio'] = X['a'] / (X['b'] + 1)\n" + BASE
    assert act(after) == {"derived_features"}


def test_same_column_transform_is_feature_engineering():
    # przekształcenie istniejącej kolumny (np. log) to też inżynieria cech
    assert act("X['a'] = np.log1p(X['a'])\n" + BASE) == {"derived_features"}


def test_custom_encoder_without_sklearn_bases():
    # własna klasa TargetEncoder bez baz sklearn zastępuje OneHotEncoder
    enc = "class TargetEncoder:\n    def fit(self, X, y=None):\n        return self\n    def transform(self, X):\n        return X\n"
    assert act(enc + BASE.replace("OneHotEncoder(handle_unknown='ignore')", "TargetEncoder()")) == {"encoding_method"}
    before = enc + BASE.replace("OneHotEncoder(handle_unknown='ignore')", "TargetEncoder()")
    assert act(before.replace("return X", "return X * 2"), before) == {"encoding_method"}


def test_refactor_to_variables_is_nothing():
    # przypadek z weryfikacji: ten sam zespół przepisany na zmienne
    before = "model = VotingClassifier(estimators=[('lr', LogisticRegression(C=1.0)), ('svc', SVC(probability=True))], voting='soft')"
    after = "lr = LogisticRegression(C=1.0)\nsvc = SVC(probability=True)\nmodel = VotingClassifier(estimators=[('lr', lr), ('svc', svc)], voting='soft')"
    assert act(after, before) == set()


def test_drop_columns_is_selection():
    assert act("X = X.drop(columns=['id', 'date'])\n" + BASE) == {"feature_selection"}


def test_smote_and_class_weight_are_balancing():
    after = BASE.replace("('classifier',", "('smote', SMOTE()), ('classifier',")
    assert act(after) == {"class_balancing"}
    assert act(BASE.replace("max_depth=5,", "max_depth=5, scale_pos_weight=3,")) == {"class_balancing"}


def test_label_encoder_on_target_is_not_encoding():
    # próbka nr 22: zakodowanie etykiety y to nie kodowanie cech
    assert act("le = LabelEncoder()\ny = le.fit_transform(y)\n" + BASE) == set()


def test_ensemble_appears_is_ensemble_not_algorithm():
    after = BASE.replace("('classifier', XGBClassifier(max_depth=5, n_estimators=200, random_state=42))",
                         "('classifier', VotingClassifier(estimators=[('x', XGBClassifier()), ('lr', LogisticRegression())]))")
    assert act(after) == {"ensemble"}


def test_unparsable_returns_none():
    assert detect_actions(BASE, "def broken(:\n") is None
