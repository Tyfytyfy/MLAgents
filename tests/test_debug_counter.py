"""Licznik prob debuggera liczy tylko biezaca iteracje."""

from langgraph.graph import add_messages

from mlagents.agents.code_execution_agent import create_return_state
from mlagents.state import CodeExecutionMessage
from mlagents.workflow import route_after_debug


def _blad(tresc="e"):
    return CodeExecutionMessage(role="assistant", content="x", type="code_execution",
                                execution_status="error", model_metrics={}, execution_logs="",
                                error_details=tresc, saved_model_path="", feature_importance={})


def _po_wykonaniu(stan, wiadomosci):
    """Komunikaty po przejsciu przez create_return_state i reduktor add_messages."""
    nowe = create_return_state(stan, wiadomosci, None, 0.0)["messages"]
    return add_messages(stan.get("messages", []), nowe)


def test_bledy_z_poprzednich_iteracji_nie_wyczerpuja_limitu():
    stan = {"data_file_path": "d.csv", "data_summary": "", "user_objective": "", "iteration_count": 1,
            "messages": []}
    for _ in range(3):                        # iteracja 1: trzy bledy
        stan["messages"] = _po_wykonaniu(stan, [_blad()])
    assert route_after_debug(stan) == "improvement_agent"

    stan["iteration_count"] = 2               # iteracja 2: pierwszy blad
    stan["messages"] = _po_wykonaniu(stan, [_blad()])
    assert route_after_debug(stan) == "code_executor_agent"


def test_kod_bez_sekcji_szablonu_jest_odrzucany(tmp_path, monkeypatch):
    # bez znacznikow szablon nie podmienia walidacji i wynik liczylby sie protokolem modelu
    import mlagents.agents.code_execution_agent as cea
    monkeypatch.setattr(cea, "get_llm", lambda *a, **k: None)
    monkeypatch.setattr(cea, "execute_python_code_with_auto_install",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("uruchomiono")))
    st = {"iteration_count": 3, "solutions_base_dir": str(tmp_path),
          "data_file_path": str(tmp_path / "vehicle.csv"), "data_summary": "",
          "user_objective": "", "change_focus": "ensemble",
          "messages": [{"type": "code_generation",
                        "generated_code": "from sklearn.svm import SVC\nmodel = SVC()\n"}]}
    out = cea.code_executor_agent_node(st)
    ostatni = out["messages"][-1]
    assert ostatni["execution_status"] == "error" and "PREDICTION" in ostatni["error_details"]
    assert ostatni["iteration"] == 3
