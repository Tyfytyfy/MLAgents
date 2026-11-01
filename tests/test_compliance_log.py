"""Zadanie 0.1: log zgodnosci w kazdej iteracji (docs/czytaj/15 Z0).

Zgodnosc liczona z logu ma byc rowna przeliczeniu analysis/compliance.py: ta sama funkcja
akcji wykonanych, ten sam punkt odniesienia (lider), ostatnia rewizja iteracji.
"""

import json

import pytest

from mlagents.control.compliance_log import (append_run_log, compliance_from_log,
                                             compliance_record)
from mlagents.control.strategy_contract import executed_actions
from mlagents.llm import generator_temperature

LIDER = """
# === FEATURE_ENGINEERING_START ===
scaler = StandardScaler()
# === FEATURE_ENGINEERING_END ===
# === ALGORITHM_SELECTION_START ===
model = SVC()
# === ALGORITHM_SELECTION_END ===
# === HYPERPARAMETERS_START ===
params = {"C": 1.0}
# === HYPERPARAMETERS_END ===
"""
ZMIANA_SKALERA = LIDER.replace("StandardScaler()", "RobustScaler()")
ZMIANA_HIPER = LIDER.replace('"C": 1.0', '"C": 10.0')


def rekord(requested, new, leader=LIDER, previous=None, **kw):
    kw.setdefault("duplicate", False)
    kw.setdefault("temperature", 0.0)
    kw.setdefault("mask_mode", "feasibility_only")
    return compliance_record(iteration=3, revision=0, requested=requested, leader_code=leader,
                             new_code=new, previous_code=previous, **kw)


def test_zgodna_zmiana_skalera():
    r = rekord("scaling_method", ZMIANA_SKALERA)
    assert r["executed"] == ["scaling_method"]
    assert r["compliant"] is True
    assert r["nothing_changed"] is False


def test_podstawienie_inna_akcja():
    r = rekord("scaling_method", ZMIANA_HIPER)
    assert r["executed"] == ["HYPERPARAMETERS"]
    assert r["compliant"] is False
    assert r["nothing_changed"] is False


def test_nic_sie_nie_zmienilo():
    r = rekord("ensemble", LIDER)
    assert r["executed"] == []
    assert r["compliant"] is False
    assert r["nothing_changed"] is True


def test_wykonane_to_dokladnie_funkcja_z_analizy():
    import analysis.compliance as ac
    # analiza i log uzywaja jednej funkcji - inaczej "zgodnosc z logu" i "przeliczenie"
    # moglyby sie rozjechac po cichu
    assert ac.executed_actions is executed_actions
    for nowy in (LIDER, ZMIANA_SKALERA, ZMIANA_HIPER):
        assert rekord("scaling_method", nowy)["executed"] == sorted(executed_actions(LIDER, nowy))


def test_bez_lidera_zgodnosc_nieznana():
    r = rekord("scaling_method", ZMIANA_SKALERA, leader="")
    assert r["compliant"] is None and r["executed"] is None and r["nothing_changed"] is None


def test_plik_identyczny_z_poprzednim():
    assert rekord("scaling_method", ZMIANA_SKALERA, previous=ZMIANA_SKALERA)["identical_to_previous"] is True
    assert rekord("scaling_method", ZMIANA_SKALERA, previous=LIDER)["identical_to_previous"] is False
    assert rekord("scaling_method", ZMIANA_SKALERA)["identical_to_previous"] is None


def test_pola_dodatkowe_i_json():
    r = rekord("scaling_method", ZMIANA_SKALERA, duplicate=True, temperature=0.7, mask_mode="off")
    assert (r["iteration"], r["revision"], r["requested"]) == (3, 0, "scaling_method")
    assert (r["duplicate"], r["temperature"], r["mask_mode"]) == (True, 0.7, "off")
    assert r["baseline"] == "leader"
    json.dumps(r)                      # musi dac sie zapisac jako jeden wiersz JSONL


def test_zapis_i_odczyt_ostatniej_rewizji(tmp_path):
    st = {"solutions_base_dir": str(tmp_path), "data_file_path": "/x/vehicle.csv"}
    # iteracja 1: pierwsza rewizja niezgodna, ostatnia zgodna -> liczy sie ostatnia
    append_run_log(st, "compliance_log.jsonl", rekord("scaling_method", ZMIANA_HIPER) | {"iteration": 1})
    append_run_log(st, "compliance_log.jsonl",
                   rekord("scaling_method", ZMIANA_SKALERA) | {"iteration": 1, "revision": 1})
    # iteracja 2: niezgodna
    append_run_log(st, "compliance_log.jsonl", rekord("ensemble", LIDER) | {"iteration": 2})
    sciezka = tmp_path / "vehicle" / "compliance_log.jsonl"
    assert sciezka.exists()
    assert compliance_from_log(sciezka) == {"ok": 1, "total": 2,
                                            "per_arm": {"scaling_method": [1, 1], "ensemble": [0, 1]}}


def test_temperatura_generatora():
    assert generator_temperature({}) == 0.0
    assert generator_temperature({"generator_temperature": None}) == 0.0
    assert generator_temperature({"generator_temperature": 0.7}) == 0.7
    with pytest.raises(ValueError):
        generator_temperature({"generator_temperature": -0.1})


def test_generator_dostaje_temperature_ze_stanu(monkeypatch):
    import mlagents.agents.code_generator_agent as cga

    class Stop(Exception):
        pass

    def falszywy_get_llm(rola, temperature=0.0, seed=None):
        raise Stop(temperature)

    monkeypatch.setattr(cga, "get_llm", falszywy_get_llm)
    with pytest.raises(Stop) as e:
        cga.code_generator_agent_node({"generator_temperature": 0.7})
    assert e.value.args[0] == 0.7


def test_runner_przekazuje_temperature(tmp_path):
    from experiments.run_controller_study import build_state
    (tmp_path / "d.csv").write_text("a,y\n1,0\n2,1\n", encoding="utf-8")
    cfg = {"_dataset_path": tmp_path / "d.csv", "dataset_name": "d", "objective": "x"}
    assert build_state(cfg, {}, "thompson", 0, None, tmp_path, 5)["generator_temperature"] == 0.0
    st = build_state(cfg, {}, "thompson", 0, None, tmp_path, 5, generator_temperature=0.7)
    assert st["generator_temperature"] == 0.7


def _zapisz(d, it, rev, kod):
    (d / f"code_{it}_{rev}.py").write_text(kod, encoding="utf-8")


def test_log_generacji_czyta_lidera_i_poprzednika_z_plikow(tmp_path):
    from mlagents.control.compliance_log import log_generation
    d = tmp_path / "vehicle"
    d.mkdir()
    _zapisz(d, 1, 0, "smiec")             # rewizja nadpisana - lider to ostatnia rewizja
    _zapisz(d, 1, 1, LIDER)
    _zapisz(d, 2, 0, ZMIANA_HIPER)        # gorsza iteracja, nie lider
    _zapisz(d, 3, 0, ZMIANA_SKALERA)
    st = {"solutions_base_dir": str(tmp_path), "data_file_path": "/x/vehicle.csv",
          "change_focus": "scaling_method", "current_best_solution": {"iteration": 1},
          "generator_temperature": 0.7, "mask_mode": "feasibility_only"}
    log_generation(st, str(d), iteration=3, revision=0, new_code=ZMIANA_SKALERA, duplicate=False)
    _zapisz(d, 3, 1, ZMIANA_SKALERA)
    log_generation(st, str(d), iteration=3, revision=1, new_code=ZMIANA_SKALERA, duplicate=True)
    r0, r1 = [json.loads(l) for l in (d / "compliance_log.jsonl").read_text().splitlines()]
    assert r0["executed"] == ["scaling_method"] and r0["compliant"] is True
    assert r0["identical_to_previous"] is False     # poprzednik = ostatni plik iteracji 2
    assert r1["identical_to_previous"] is True      # poprzednik = rewizja 0 tej iteracji
    assert r1["duplicate"] is True
    assert (r0["temperature"], r0["mask_mode"]) == (0.7, "feasibility_only")


def test_log_generacji_pomija_iteracje_bez_zamowienia(tmp_path):
    from mlagents.control.compliance_log import log_generation
    st = {"solutions_base_dir": str(tmp_path), "data_file_path": "/x/v.csv"}
    log_generation(st, str(tmp_path), iteration=0, revision=0, new_code=LIDER, duplicate=False)
    assert not (tmp_path / "v" / "compliance_log.jsonl").exists()


def test_log_generacji_bez_lidera_na_dysku(tmp_path):
    from mlagents.control.compliance_log import log_generation
    st = {"solutions_base_dir": str(tmp_path), "data_file_path": "/x/v.csv",
          "change_focus": "ensemble", "current_best_solution": {"iteration": 5}}
    log_generation(st, str(tmp_path / "v"), iteration=6, revision=0, new_code=LIDER, duplicate=False)
    r = json.loads((tmp_path / "v" / "compliance_log.jsonl").read_text())
    assert r["compliant"] is None                   # brak pliku lidera: nie zgadujemy


def test_wykonawca_zapisuje_log_takze_dla_duplikatu(tmp_path, monkeypatch):
    """Integracja z code_executor_agent_node na sciezce duplikatu - bez uruchamiania kodu i LLM."""
    import mlagents.agents.code_execution_agent as cea
    from mlagents.control.strategy_contract import config_fingerprint

    monkeypatch.setattr(cea, "get_llm", lambda *a, **k: None)
    d = tmp_path / "vehicle"
    d.mkdir()
    _zapisz(d, 1, 0, LIDER)
    st = {"iteration_count": 3, "solutions_base_dir": str(tmp_path),
          "data_file_path": str(tmp_path / "vehicle.csv"), "enforce_protocol": False,
          "change_focus": "ensemble", "current_best_solution": {"iteration": 1},
          "mask_mode": "feasibility_only", "data_summary": "", "user_objective": "",
          "messages": [{"type": "code_generation", "generated_code": LIDER}],
          "seen_code_hashes": [config_fingerprint(LIDER)]}
    out = cea.code_executor_agent_node(st)
    assert out["duplicate_count"] == 1
    r = json.loads((d / "compliance_log.jsonl").read_text())
    assert r["iteration"] == 3 and r["requested"] == "ensemble"
    assert r["duplicate"] is True and r["nothing_changed"] is True and r["compliant"] is False


def test_no_stop_kontynuuje_po_osiagnieciu_celu():
    # --no-stop: cel osiagniety nie konczy przebiegu, konczy go dopiero limit iteracji
    from mlagents.workflow import route_after_validation
    msg = {"type": "validation", "validation_status": "passed"}
    assert route_after_validation({"messages": [msg]}) == "question_generator_agent"
    assert route_after_validation({"messages": [msg], "ignore_stop_target": True}) == "improvement_agent"
