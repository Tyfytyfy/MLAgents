"""Dopasowanie z etykietami na pelnych danych, poza foldami szablonu."""

from mlagents.codegen.evaluation_template import enforce_evaluation_protocol
from mlagents.utils.fit_leakage import supervised_fit_outside_folds
from mlagents.utils.static_check import check_code


def _skrypt(fe: str, hp: str = "model = LogisticRegression()") -> str:
    kod = f"""# === IMPORTS_START ===
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectKBest
# === IMPORTS_END ===
# === DATA_LOADING_START ===
data = pd.read_csv('data.csv')
X, y = data.drop(columns=['t']), data['t']
# === DATA_LOADING_END ===
# === FEATURE_ENGINEERING_START ===
{fe}
# === FEATURE_ENGINEERING_END ===
# === DATA_SPLITTING_START ===
# === DATA_SPLITTING_END ===
# === HYPERPARAMETERS_START ===
{hp}
# === HYPERPARAMETERS_END ===
# === MODEL_TRAINING_START ===
# === MODEL_TRAINING_END ===
# === PREDICTION_START ===
# === PREDICTION_END ===
"""
    return enforce_evaluation_protocol(kod)[0]


def test_wybor_cech_na_pelnych_danych_to_przeciek():
    kod = _skrypt("X = SelectKBest(k=3).fit_transform(X, y)")
    assert supervised_fit_outside_folds(kod)
    ok, opis = check_code(kod)
    assert not ok and "WYCIEK" in opis


def test_ocena_cech_po_etykietach_na_pelnych_danych_to_przeciek():
    # Z1, north-mini-code na vehicle: wybor kolumn po informacji wzajemnej przed foldami
    kod = _skrypt("from sklearn.feature_selection import mutual_info_classif\n"
                  "mi = mutual_info_classif(X, y, random_state=0)\n"
                  "X = X[X.columns[mi.argsort()[-3:]]]")
    (opis,) = supervised_fit_outside_folds(kod)
    assert "mutual_info_classif() z etykietami" in opis
    import sklearn.feature_selection as fs  # noqa: F401
    assert supervised_fit_outside_folds(_skrypt("s = fs.chi2(X, y)"))
    # wewnatrz wlasnego transformatora (w obrebie foldu) - poprawne
    assert supervised_fit_outside_folds(_skrypt(
        "class S:\n    def fit(self, X, y):\n        self.s = mutual_info_classif(X, y)")) == []


def test_wybor_cech_w_pipelinie_i_cechy_wierszowe_sa_poprawne():
    from sklearn.pipeline import Pipeline  # noqa: F401  (tylko dla czytelnosci przykladu)
    kod = _skrypt("X['r'] = X['a'] / (X['b'] + 1)",
                  "from sklearn.pipeline import Pipeline\n"
                  "model = Pipeline([('s', SelectKBest(k=3)), ('c', LogisticRegression())])")
    assert supervised_fit_outside_folds(kod) == []


def test_metoda_fit_wlasnej_klasy_i_petla_po_foldach_nie_sa_przeciekiem():
    kod = _skrypt("class W:\n    def fit(self, X, y):\n        self.m = LogisticRegression().fit(X, y)\n"
                  "for tr in [[0, 1]]:\n    LogisticRegression().fit(X.iloc[tr], y.iloc[tr])")
    assert supervised_fit_outside_folds(kod) == []


def test_szablon_sam_dopasowuje_w_foldach():
    assert supervised_fit_outside_folds(_skrypt("pass")) == []


def test_statystyki_kolumn_w_sekcji_cech():
    from mlagents.utils.fit_leakage import column_statistics_in_feature_engineering as f
    kod = ("# === FEATURE_ENGINEERING_START ===\n"
           "prog = X['a'].median()\n"                       # caly zbior: przeciek
           "X['b_hi'] = (X['b'] > X['b'].quantile(0.9)).astype(int)\n"
           "X['sr'] = X[['a', 'b']].mean(axis=1)\n"         # po wierszu: dozwolone
           "X['r'] = X['a'] / (X['b'] + 1)\n"
           "class T:\n    def fit(self, X, y=None):\n        self.m = X.median()\n        return self\n"
           "# === FEATURE_ENGINEERING_END ===\n"
           "srednia = X['a'].mean()\n")                      # poza sekcja cech: nie ta regula
    opisy = f(kod)
    assert [o.split(":")[0] for o in opisy] == ["linia 2", "linia 3"]


def test_plik_z_testu_odbiorczego_mfeat_jest_odrzucany():
    from mlagents.utils.fit_leakage import column_statistics_in_feature_engineering as f
    kod = ("# === FEATURE_ENGINEERING_START ===\n"
           "variances = X[numeric_cols].var()\n"
           "for col in variances.nlargest(3).index:\n"
           "    X[f'bin_{col}'] = (X[col] > X[col].median()).astype(int)\n"
           "# === FEATURE_ENGINEERING_END ===\n")
    assert len(f(kod)) == 3
