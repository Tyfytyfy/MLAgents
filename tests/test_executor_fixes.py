"""Poprawki wykonawcy (--executor-fixes): strojenie, start od sondy, proby wobec lidera."""

from mlagents.agent_utils.code_generator_utils import (create_start_from_probe_note,
                                                      create_tried_on_leader_note,
                                                      create_tuning_prompt, leader_id)
from mlagents.agents.code_generator_agent import run_history_for_prompt

LIDER = {"generated_code": "# === HYPERPARAMETERS_START ===\nmodel = X()\n# === HYPERPARAMETERS_END ===\n"}


def test_leader_id_stabilny_i_pusty_bez_kodu():
    assert leader_id(LIDER) == leader_id(dict(LIDER))
    assert leader_id(None) == "" and leader_id({}) == ""


def test_prompt_strojenia_nie_obiecuje_x_train():
    p = create_tuning_prompt(LIDER["generated_code"], "SVC")
    assert "RandomizedSearchCV" in p and "new_hyperparameters_code" in p
    assert "NO X_train" in p


def test_start_od_sondy_bierze_najlepszy_punkt():
    note = create_start_from_probe_note([
        {"model": "SVC", "scaler": "StandardScaler", "accuracy": 0.81},
        {"model": "LogisticRegression", "scaler": "StandardScaler", "accuracy": 0.79}])
    assert "SVC with StandardScaler" in note
    assert create_start_from_probe_note([]) == ""


def _stan(fixes: bool) -> dict:
    lid = leader_id(LIDER)
    return {"executor_fixes": fixes, "change_focus": "ensemble",
            "current_best_solution": LIDER, "seen_code_hashes": [],
            "trial_log": [
                {"iteration": 2, "strategy": "ensemble", "leader": lid,
                 "fingerprint": "algo:VotingClassifier", "accuracy": 0.779},
                {"iteration": 3, "strategy": "ensemble", "leader": "inny",
                 "fingerprint": "algo:Stacking", "accuracy": 0.70},
                {"iteration": 4, "strategy": "scaling_method", "leader": lid,
                 "fingerprint": "scaler:Robust", "accuracy": 0.78}]}


def test_proby_tej_akcji_wobec_lidera_tylko_z_flaga():
    tekst = run_history_for_prompt(_stan(True))
    assert "WAS ALREADY APPLIED TO THIS SAME LEADER 1 time(s)" in tekst
    assert "VotingClassifier" in tekst and "Stacking" not in tekst
    assert "ALREADY APPLIED" not in run_history_for_prompt(_stan(False))


def test_notatka_pusta_bez_prob():
    assert create_tried_on_leader_note("ensemble", []) == ""


def test_flaga_jest_w_schemacie_stanu():
    # LangGraph po cichu odrzuca klucze spoza MLState - tak flaga zginela w pierwszym pilotazu
    from mlagents.state import MLState
    assert "executor_fixes" in MLState.__annotations__


def test_replace_section_nie_psuje_odwroconych_kresek():
    from mlagents.agent_utils.code_generator_utils import replace_section
    kod = "# === A_START ===\nx = 1\n# === A_END ==="
    nowy = 's = "a\\tb"; r = r"\\d+\\1"'
    assert nowy in replace_section(kod, "A", nowy)


def test_zespol_dopisuje_importy_zamiast_je_kasowac():
    from mlagents.agents.code_generator_agent import _extend_algorithm_selection
    kod = ("# === ALGORITHM_SELECTION_START ===\nfrom sklearn.svm import SVC\n"
           "# === ALGORITHM_SELECTION_END ===")
    wynik = _extend_algorithm_selection(kod, "from sklearn.ensemble import VotingClassifier")
    assert "import SVC" in wynik and "import VotingClassifier" in wynik


def test_kontekst_danych_ma_prawdziwe_kolumny_i_klasy(tmp_path):
    from mlagents.agent_utils.code_generator_utils import (create_feature_engineering_update_prompt,
                                                          data_context_for_prompt)
    (tmp_path / "d.csv").write_text("RADIUS_RATIO,kolor,Class\n1,a,bus\n3,b,van\n2,a,bus\n")
    ctx = data_context_for_prompt(str(tmp_path / "d.csv"), "Class", "Vehicle   silhouettes")
    assert "RADIUS_RATIO: numeric" in ctx and "kolor: categorical" in ctx
    assert "bus (2)" in ctx and "Vehicle silhouettes" in ctx and "Class:" not in ctx
    p = create_feature_engineering_update_prompt("kod", "derived_features", {}, ctx)
    assert "DOMAIN KNOWLEDGE" in p and "RADIUS_RATIO" in p
    assert "DOMAIN KNOWLEDGE" not in create_feature_engineering_update_prompt("kod", "scaling_method", {}, ctx)


def test_strojenie_boostingu_ma_wczesne_zatrzymanie():
    # steel-plates-fault, seed 21: HGB lr=0,254, l2=0,0075 rozjechal sie na jednym foldzie (0,27)
    p = create_tuning_prompt(LIDER["generated_code"], "HistGradientBoostingClassifier")
    assert "early_stopping=True" in p and "loguniform(1e-2, 0.3)" not in p


def test_raport_dostaje_limit_czasu_petli(tmp_path, monkeypatch):
    import mlagents.codegen.report_eval as re_
    limity = []
    monkeypatch.setattr(re_, "with_seed", lambda c, s: c)
    monkeypatch.setattr(re_, "run_once", lambda c, p, t: limity.append(t) or 0.8)
    assert re_.report_eval("kod", "d.csv", time_limit=1800)["report_n"] == 5
    assert set(limity) == {1800}


def test_proba_nie_odrzuca_wczesnego_zatrzymania(tmp_path):
    # 25 wierszy na klase, 2 foldy zewnetrzne, 3 wewnetrzne: 10% na wczesne zatrzymanie < liczba klas
    import numpy as np
    import pandas as pd
    from mlagents.utils.smoke_run import smoke_run
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(700, 4)), columns=list("abcd"))
    df["Class"] = np.repeat(list("ABCDEFG"), 100)
    df.to_csv(tmp_path / "d.csv", index=False)
    kod = ("import pandas as pd\nfrom sklearn.ensemble import HistGradientBoostingClassifier\n"
           "from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_score\n"
           "data = pd.read_csv('data.csv')\nX = data.drop(columns=['Class']); y = data['Class']\n"
           "model = RandomizedSearchCV(HistGradientBoostingClassifier(early_stopping=True, max_iter=20),"
           " {'learning_rate': [0.05, 0.1]}, n_iter=2, cv=StratifiedKFold(n_splits=3), random_state=0)\n"
           "print('Accuracy:', cross_val_score(model, X, y, cv=StratifiedKFold(n_splits=10)).mean())\n")
    ok, opis = smoke_run(kod, str(tmp_path / "d.csv"), "Class")
    assert ok, opis
