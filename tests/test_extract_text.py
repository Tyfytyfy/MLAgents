from mlagents.utils.extract_text import extract_hyperparameters_from_code, extract_param_value


def test_wielokropek_w_wartosci_nie_wywraca_parsera():
    # przebiegi Z4 z ziarnem 11 padaly na "n_estimators=100..." w kodzie modelu
    kod = "model = RandomForestClassifier(n_estimators=100..., max_depth=8)"
    hp = extract_hyperparameters_from_code(kod)
    assert hp["n_estimators"] == "100..."
    assert hp["max_depth"] == 8


def test_liczby_nadal_parsowane():
    assert extract_param_value("C=0.5, solver='saga'", "C", 1.0) == 0.5
    assert extract_param_value("C=0.5, solver='saga'", "solver", None) == "saga"
