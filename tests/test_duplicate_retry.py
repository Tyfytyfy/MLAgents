"""Duplikat (--executor-fixes): jedna ponowna generacja w tej samej iteracji z informacja zwrotna."""

import pytest

import mlagents.agents.code_execution_agent as cea
from mlagents.control.strategy_contract import config_fingerprint
from mlagents.state import CodeExecutionMessage
from mlagents.workflow import route_after_execution

KOD = "from sklearn.svm import SVC\nmodel = SVC()\n"


def _stan(tmp_path, wiadomosci, lider_it=3, lider_fp=None, fixes=True):
    fp = config_fingerprint(KOD)
    return {"iteration_count": 5, "solutions_base_dir": str(tmp_path),
            "data_file_path": str(tmp_path / "vehicle.csv"), "data_summary": "",
            "user_objective": "", "change_focus": "ensemble", "enforce_protocol": False,
            "executor_fixes": fixes, "seen_code_hashes": [fp],
            "fingerprint_metrics": {fp: {"accuracy": 0.8121}},
            "current_best_solution": {"iteration": lider_it, "generated_code": KOD},
            "trial_log": [{"iteration": lider_it, "status": "success",
                           "fingerprint": lider_fp or fp, "accuracy": 0.8121}],
            "messages": wiadomosci + [{"type": "code_generation", "generated_code": KOD}]}


@pytest.fixture(autouse=True)
def _bez_llm_i_wykonania(monkeypatch):
    monkeypatch.setattr(cea, "get_llm", lambda *a, **k: None)
    monkeypatch.setattr(cea, "execute_python_code_with_auto_install",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("duplikat wykonany")))


def test_pierwszy_duplikat_wraca_do_generatora_z_informacja(tmp_path):
    out = cea.code_executor_agent_node(_stan(tmp_path, []))
    m = out["messages"][-1]
    assert m["execution_status"] == "duplicate_retry" and m["iteration"] == 5
    assert "CURRENT LEADER UNCHANGED" in m["error_details"] and "0.8121" in m["error_details"]
    assert route_after_execution(out) == "code_generator_agent"


def test_powtorka_wczesniejszej_proby_wskazuje_iteracje(tmp_path):
    st = _stan(tmp_path, [], lider_fp="inny")
    st["trial_log"].append({"iteration": 2, "status": "success",
                            "fingerprint": config_fingerprint(KOD), "accuracy": 0.8121})
    m = cea.code_executor_agent_node(st)["messages"][-1]
    assert "iteration 2" in m["error_details"] and "UNCHANGED" not in m["error_details"]


def test_druga_powtorka_w_tej_samej_iteracji_konczy_iteracje(tmp_path):
    poprzednia = CodeExecutionMessage(role="assistant", content="x", type="code_execution",
                                      execution_status="duplicate_retry", model_metrics={},
                                      execution_logs="", error_details="", saved_model_path="",
                                      feature_importance={})
    poprzednia["iteration"] = 5
    out = cea.code_executor_agent_node(_stan(tmp_path, [poprzednia]))
    assert out["messages"][-1]["execution_status"] == "duplicate"
    assert out["messages"][-1]["model_metrics"] == {"accuracy": 0.8121}


def test_bez_flagi_stare_zachowanie(tmp_path):
    out = cea.code_executor_agent_node(_stan(tmp_path, [], fixes=False))
    assert out["messages"][-1]["execution_status"] == "duplicate"


def test_galaz_zespolu_dostaje_informacje_zwrotna(monkeypatch):
    import mlagents.agents.code_generator_agent as cga
    prompty = []

    class _Llm:
        def invoke(self, wiad, **k):
            from langchain_core.messages import AIMessage
            prompty.append(wiad[0].content)
            return AIMessage(content='{"new_algorithm_selection_code": "", "new_hyperparameters_code": "model = 1"}',
                             usage_metadata={"input_tokens": 0, "output_tokens": 0, "total_tokens": 0})
    monkeypatch.setattr(cga, "get_llm", lambda *a, **k: _Llm())
    st = {"change_focus": "ensemble", "iteration_count": 5, "data_file_path": "d.csv",
          "data_summary": "", "user_objective": "",
          "current_best_solution": {"iteration": 3, "generated_code": KOD},
          "messages": [{"type": "code_execution", "execution_status": "duplicate_retry",
                        "error_details": "DUPLICATE - NOT EXECUTED.\nX", "iteration": 5}]}
    cga.code_generator_agent_node(st)
    assert prompty and "DUPLICATE - NOT EXECUTED" in prompty[0]


def _wiad(status, iteracja=3):
    return {"type": "code_execution", "execution_status": status, "iteration": iteracja}


def test_ponowna_proba_probkuje_z_ziarnem_zaleznym_od_iteracji():
    from mlagents.llm import RETRY_TEMPERATURE, generation_params
    stan = {"executor_fixes": True, "controller_seed": 0, "iteration_count": 3,
            "messages": [_wiad("success", 2), _wiad("duplicate_retry")]}
    t, ziarno = generation_params(stan)
    assert t == RETRY_TEMPERATURE and ziarno is not None
    # odtwarzalne, ale rozne miedzy iteracjami i przebiegami - stale ziarno to znow T=0
    assert generation_params(dict(stan))[1] == ziarno
    assert generation_params({**stan, "iteration_count": 4})[1] != ziarno
    assert generation_params({**stan, "controller_seed": 1})[1] != ziarno


def test_pierwsza_proba_i_bez_flagi_zostaje_temperatura_badania():
    from mlagents.llm import generation_params
    assert generation_params({"executor_fixes": True, "messages": [_wiad("success")]}) == (0.0, None)
    assert generation_params({"messages": [_wiad("duplicate_retry")]}) == (0.0, None)


def test_seed_trafia_do_modelu_lokalnego(monkeypatch):
    from mlagents.llm import get_llm
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("LLM_MODEL", "qwen")
    assert get_llm("code_generator_agent", temperature=0.7, seed=5).seed == 5
    assert get_llm("code_generator_agent").seed is None


def test_log_zgodnosci_zapisuje_temperature_i_ziarno_proby(tmp_path):
    import json
    from mlagents.control.compliance_log import LOG_NAME, log_generation
    stan = {"executor_fixes": True, "change_focus": "scaling_method", "iteration_count": 3,
            "controller_seed": 0, "messages": [_wiad("duplicate_retry")]}
    log_generation(stan, str(tmp_path), 3, 1, "kod", duplicate=False)
    rekord = json.loads((tmp_path / LOG_NAME).read_text().splitlines()[-1])
    assert rekord["temperature"] == 0.7 and rekord["seed"] is not None
