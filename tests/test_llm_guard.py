"""Bezpiecznik kosztow: MLAGENTS_LOCAL_ONLY=1 blokuje kazdego dostawce poza lokalnym serwerem.

Na serwerze badan nic nie moze po cichu trafic do platnego API - takze przez nadpisanie
jednej roli (LLM_MODEL_<ROLA>=openai:...), ktore omija LLM_PROVIDER=ollama.
"""

import pytest

from mlagents import llm

ROLE = ["code_generator_agent", "improvement_agent", "target_agent", "data_agent"]


@pytest.fixture(autouse=True)
def czyste_srodowisko(monkeypatch):
    for k in ("LLM_PROVIDER", "LLM_MODEL", "MLAGENTS_LOCAL_ONLY",
              *(f"LLM_MODEL_{r.upper()}" for r in ROLE)):
        monkeypatch.delenv(k, raising=False)


def test_bez_bezpiecznika_nic_sie_nie_zmienia(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-nieprawdziwy")
    assert llm.get_llm("code_generator_agent") is not None     # konstrukcja, bez wywolania


def test_bezpiecznik_blokuje_domyslne_openai(monkeypatch):
    monkeypatch.setenv("MLAGENTS_LOCAL_ONLY", "1")
    with pytest.raises(RuntimeError, match="MLAGENTS_LOCAL_ONLY"):
        llm.get_llm("code_generator_agent")


def test_bezpiecznik_blokuje_nadpisanie_jednej_roli(monkeypatch):
    monkeypatch.setenv("MLAGENTS_LOCAL_ONLY", "1")
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("LLM_MODEL", "qwen3.8:27b")
    monkeypatch.setenv("LLM_MODEL_TARGET_AGENT", "anthropic:claude-opus-5")
    assert llm.get_llm("code_generator_agent") is not None
    with pytest.raises(RuntimeError, match="anthropic"):
        llm.get_llm("target_agent")


def test_bezpiecznik_przepuszcza_lokalny(monkeypatch):
    monkeypatch.setenv("MLAGENTS_LOCAL_ONLY", "1")
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("LLM_MODEL", "qwen3.8:27b")
    m = llm.get_llm("code_generator_agent", temperature=0.7)
    assert m.temperature == 0.7


def test_raport_platnych_rol(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("LLM_MODEL", "qwen3.8:27b")
    monkeypatch.setenv("LLM_MODEL_TARGET_AGENT", "openai:gpt-4o")
    assert llm.paid_roles(ROLE) == {"target_agent": "openai"}


def test_sprawdzenie_modelu_odmawia_platnego_bez_flagi(monkeypatch):
    import importlib.util
    from pathlib import Path
    sciezka = Path(__file__).resolve().parents[1] / "deploy" / "llm_check.py"
    spec = importlib.util.spec_from_file_location("llm_check", sciezka)
    lc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lc)
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setattr(lc.llm, "get_llm", lambda *a, **k: pytest.fail("nie wolno wywolac"))
    assert lc.main(["--n", "1"]) == 2
