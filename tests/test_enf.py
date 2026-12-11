"""Ramię ENF (par_automation/protokol_v2.md §6): wymuszanie wykonania zamówionej akcji detektorem AST."""

import json

import pytest

import mlagents.agents.code_execution_agent as cea
from mlagents.control.enf import enf_check, is_clean_narrow
from mlagents.workflow import route_after_execution

LIDER = """from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
# === HYPERPARAMETERS_START ===
model = Pipeline([('scaler', StandardScaler()), ('clf', LogisticRegression(C=1.0))])
# === HYPERPARAMETERS_END ===
"""
CZYSTY = LIDER.replace("LogisticRegression(C=1.0)", "RandomForestClassifier(n_estimators=200)").replace(
    "from sklearn.linear_model import LogisticRegression", "from sklearn.ensemble import RandomForestClassifier")
Z_BALANSEM = CZYSTY.replace("RandomForestClassifier(n_estimators=200)",
                            "RandomForestClassifier(n_estimators=200, class_weight='balanced')")
Z_DODATKIEM = CZYSTY.replace("StandardScaler()", "MinMaxScaler()").replace("import StandardScaler", "import MinMaxScaler")
NIEWYKONANA = LIDER.replace("C=1.0", "C=0.5")
NIEPARSOWALNY = "def (:\n"


# --- logika warunku przyjęcia -----------------------------------------------------------------------------------

def test_czysta_zmiana_algorytmu_przyjeta():
    ok, d, _ = enf_check("ALGORITHM_SELECTION", LIDER, CZYSTY)
    assert ok is True and d == ["ALGORITHM_SELECTION"]


def test_balansowanie_przy_zmianie_algorytmu_dozwolone():
    ok, d, _ = enf_check("ALGORITHM_SELECTION", LIDER, Z_BALANSEM)
    assert ok is True and set(d) == {"ALGORITHM_SELECTION", "class_balancing"}


def test_dodatkowa_zmiana_odrzucona():
    ok, d, powod = enf_check("ALGORITHM_SELECTION", LIDER, Z_DODATKIEM)
    assert ok is False and "scaling_method" in d and "scaling_method" in powod


def test_niewykonana_akcja_odrzucona():
    ok, d, powod = enf_check("ALGORITHM_SELECTION", LIDER, NIEWYKONANA)
    assert ok is False and "NIE" in powod


def test_balansowanie_dozwolone_tylko_przy_zmianie_algorytmu():
    assert is_clean_narrow("HYPERPARAMETERS", ["HYPERPARAMETERS", "class_balancing"]) is False
    assert is_clean_narrow("ALGORITHM_SELECTION", ["ALGORITHM_SELECTION", "class_balancing"]) is True


def test_nieparsowalny_i_brak_lidera_bez_rozstrzygniecia():
    assert enf_check("ALGORITHM_SELECTION", LIDER, NIEPARSOWALNY)[0] is None
    assert enf_check("ALGORITHM_SELECTION", None, CZYSTY)[0] is None


# --- ścieżka w code_execution_agent ------------------------------------------------------------------------------

class _Wykonano(Exception):
    pass


@pytest.fixture(autouse=True)
def _bez_wykonania(monkeypatch):
    monkeypatch.setattr(cea, "get_llm", lambda *a, **k: None)

    def _stop(*a, **k):
        raise _Wykonano()
    monkeypatch.setattr(cea, "execute_python_code_with_auto_install", _stop)


def _stan(tmp_path, kod, flaga=True, zrodlo=None, proby=0):
    sol = tmp_path / "vehicle"
    sol.mkdir(exist_ok=True)
    (sol / "code_3_0.py").write_text(LIDER, encoding="utf-8")     # lider zapisany jak w pętli (po podmianie)
    gen = {"type": "code_generation", "generated_code": kod}
    if zrodlo:
        gen["source"] = zrodlo
    st = {"iteration_count": 5, "solutions_base_dir": str(tmp_path), "data_file_path": str(tmp_path / "vehicle.csv"),
          "data_summary": "", "user_objective": "", "change_focus": "ALGORITHM_SELECTION",
          "enforce_protocol": False, "prescreen": False, "seen_code_hashes": [], "contract_attempts": proby,
          "current_best_solution": {"iteration": 3, "generated_code": "SUROWY TEKST LIDERA SPRZED PODMIANY"},
          "trial_log": [], "messages": [gen]}
    if flaga:
        st.update(enforce_contract=True, contract_detector="ast")
    return st


def _enf_log(tmp_path):
    p = tmp_path / "vehicle" / "enf_log.jsonl"
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()] if p.exists() else []


def test_bez_flagi_kod_idzie_do_wykonania_i_brak_logu(tmp_path):
    with pytest.raises(_Wykonano):
        cea.code_executor_agent_node(_stan(tmp_path, Z_DODATKIEM, flaga=False))
    assert _enf_log(tmp_path) == []


def test_z_flaga_dodatkowa_zmiana_wraca_do_generatora(tmp_path):
    out = cea.code_executor_agent_node(_stan(tmp_path, Z_DODATKIEM))
    m = out["messages"][-1]
    assert m["execution_status"] == "contract_failed" and "scaling_method" in m["error_details"]
    assert route_after_execution(out) == "code_generator_agent"
    assert out["contract_attempts"] == 1
    log = _enf_log(tmp_path)
    assert log[-1]["accepted"] is False and log[-1]["rejected"] is True and log[-1]["source"] == "generator"


def test_lider_czytany_z_pliku_a_nie_ze_stanu(tmp_path):
    # surowy tekst w stanie jest nieparsowalny; gdyby porównanie szło na nim, wynik byłby None i kod by przeszedł
    with pytest.raises(_Wykonano):
        cea.code_executor_agent_node(_stan(tmp_path, CZYSTY))
    assert _enf_log(tmp_path)[-1]["D"] == ["ALGORITHM_SELECTION"]


def test_z_flaga_balansowanie_przy_zmianie_algorytmu_wykonane(tmp_path):
    with pytest.raises(_Wykonano):
        cea.code_executor_agent_node(_stan(tmp_path, Z_BALANSEM))
    assert _enf_log(tmp_path)[-1]["accepted"] is True


def test_z_flaga_naprawa_debuggera_nie_jest_wymuszana(tmp_path):
    with pytest.raises(_Wykonano):
        cea.code_executor_agent_node(_stan(tmp_path, Z_DODATKIEM, zrodlo="debugger"))
    assert _enf_log(tmp_path)[-1]["source"] == "debugger" and _enf_log(tmp_path)[-1]["accepted"] is None


def test_z_flaga_nieparsowalny_bez_odrzucenia(tmp_path):
    with pytest.raises(_Wykonano):
        cea.code_executor_agent_node(_stan(tmp_path, NIEPARSOWALNY))
    assert _enf_log(tmp_path)[-1]["accepted"] is None


def test_po_dwoch_odrzuceniach_kod_jest_wykonywany(tmp_path):
    with pytest.raises(_Wykonano):
        cea.code_executor_agent_node(_stan(tmp_path, Z_DODATKIEM, proby=2))
    log = _enf_log(tmp_path)[-1]
    assert log["accepted"] is False and log["rejected"] is False


def test_contract_ok_jak_w_kontroli_nie_scisly(tmp_path, monkeypatch):
    wywolania = []
    orig = cea.check_contract

    def _spy(*a, **k):
        wywolania.append(k.get("strict"))
        return orig(*a, **k)
    monkeypatch.setattr(cea, "check_contract", _spy)
    with pytest.raises(_Wykonano):
        cea.code_executor_agent_node(_stan(tmp_path, CZYSTY))
    assert wywolania == [False]      # od contract_ok zależy aktualizacja sterownika: ta sama reguła w obu ramionach


def test_debugger_oznacza_zrodlo():
    import inspect
    import mlagents.agents.debugger_agent as dbg
    assert 'source="debugger"' in inspect.getsource(dbg)
