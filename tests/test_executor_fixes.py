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
