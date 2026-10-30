"""Licznik wydatkow Anthropic i parametry dostawcow - bez sieci.

Wywolania API sa podmienione na atrape zwracajaca `usage_metadata`, wiec testy nic nie
kosztuja i sprawdzaja to, co ma chronic kredyt: brak limitu, wyczerpany limit, model bez ceny.
"""

import json

import pytest
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage

from mlagents import llm, llm_budget
from mlagents.control.compliance_log import compliance_record


@pytest.fixture(autouse=True)
def srodowisko(monkeypatch, tmp_path):
    for k in ("LLM_PROVIDER", "LLM_MODEL", "MLAGENTS_LOCAL_ONLY", "MLAGENTS_BUDGET_USD",
              "LLM_THINKING", "LLM_EFFORT", "LOCAL_CHAT_TEMPLATE_KWARGS",
              "LLM_MODEL_CODE_GENERATOR_AGENT"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("MLAGENTS_SPEND_LEDGER", str(tmp_path / "spend.jsonl"))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-nieprawdziwy")


def _atrapa(monkeypatch, wej=1000, wyj=500, czyt=0):
    wywolania = []

    def invoke(self, *a, **k):
        wywolania.append(self)
        return AIMessage(content=[{"type": "text", "text": "ok"}], usage_metadata={
            "input_tokens": wej, "output_tokens": wyj, "total_tokens": wej + wyj,
            "input_token_details": {"cache_read": czyt}})
    monkeypatch.setattr(ChatAnthropic, "invoke", invoke)
    return wywolania


def _anthropic(monkeypatch, model="claude-haiku-5-5"):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("LLM_MODEL", model)


def test_bez_limitu_model_sie_nie_buduje(monkeypatch):
    _anthropic(monkeypatch)
    with pytest.raises(llm_budget.BudgetExceeded, match="MLAGENTS_BUDGET_USD"):
        llm.get_llm("code_generator_agent")


def test_model_bez_ceny_odrzucony(monkeypatch):
    _anthropic(monkeypatch, "claude-nieznany-9")
    monkeypatch.setenv("MLAGENTS_BUDGET_USD", "5")
    with pytest.raises(llm_budget.BudgetExceeded, match="Brak ceny"):
        llm.get_llm("code_generator_agent")


def test_koszt_wywolania_trafia_do_ksiegi(monkeypatch):
    _anthropic(monkeypatch)
    monkeypatch.setenv("MLAGENTS_BUDGET_USD", "5")
    _atrapa(monkeypatch, wej=1000, wyj=500)
    odp = llm.get_llm("code_generator_agent").invoke("x")
    assert odp.content == "ok"
    wiersz = json.loads(open(llm_budget.ledger_path()).read())
    # Haiku 5.5: 0,10 $ / 0,50 $ za 1M
    assert wiersz["usd"] == pytest.approx((1000 * 0.10 + 500 * 0.50) / 1e6)
    assert wiersz["role"] == "code_generator_agent" and wiersz["model"] == "claude-haiku-5-5"


def test_cache_i_dlugi_prompt():
    u = {"input_tokens": 2000, "output_tokens": 0, "input_token_details": {"cache_read": 1000}}
    assert llm_budget.cost_usd("claude-sonnet-5-5", u) == pytest.approx(
        (1000 * 2.0 + 1000 * 2.0 * 0.1) / 1e6)
    dlugi = {"input_tokens": 150_000, "output_tokens": 0}
    assert llm_budget.cost_usd("claude-haiku-5-5", dlugi) == pytest.approx(150_000 * 0.50 / 1e6)


def test_wyczerpany_limit_blokuje_kolejne_wywolanie(monkeypatch):
    _anthropic(monkeypatch, "claude-sonnet-5-5")
    monkeypatch.setenv("MLAGENTS_BUDGET_USD", "0.01")
    wywolania = _atrapa(monkeypatch, wej=1000, wyj=1000)      # 0,012 $ za wywolanie
    model = llm.get_llm("code_generator_agent")
    model.invoke("x")
    with pytest.raises(llm_budget.BudgetExceeded, match="wyczerpany"):
        model.invoke("x")
    assert len(wywolania) == 1                                 # drugie nie wyszlo


def test_ksiega_wspolna_dla_przebiegow(monkeypatch):
    _anthropic(monkeypatch)
    monkeypatch.setenv("MLAGENTS_BUDGET_USD", "5")
    _atrapa(monkeypatch)
    llm.get_llm("code_generator_agent").invoke("x")
    llm.get_llm("improvement_agent").invoke("y")              # nowy obiekt, ta sama ksiega
    assert llm_budget.spent_usd() == pytest.approx(2 * (1000 * 0.10 + 500 * 0.50) / 1e6)


def test_bind_tools_tez_liczone(monkeypatch):
    _anthropic(monkeypatch)
    monkeypatch.setenv("MLAGENTS_BUDGET_USD", "5")
    _atrapa(monkeypatch)

    def narzedzie(a: int) -> int:
        """Zwraca a."""
        return a
    llm.get_llm("code_generator_agent").bind_tools([narzedzie]).invoke("x")
    assert llm_budget.spent_usd() > 0


def test_stream_zablokowany(monkeypatch):
    _anthropic(monkeypatch)
    monkeypatch.setenv("MLAGENTS_BUDGET_USD", "5")
    with pytest.raises(NotImplementedError):
        next(iter(llm.get_llm("code_generator_agent").stream("x")))


@pytest.mark.parametrize("model", ["claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5"])
def test_claude_5_5_bez_temperatury(monkeypatch, model):
    _anthropic(monkeypatch, model)
    monkeypatch.setenv("MLAGENTS_BUDGET_USD", "5")
    m = llm.get_llm("code_generator_agent", temperature=0.0)
    assert m.temperature is None
    assert llm.temperature_applied("code_generator_agent") is False


def test_thinking_i_effort(monkeypatch):
    _anthropic(monkeypatch)
    monkeypatch.setenv("MLAGENTS_BUDGET_USD", "5")
    monkeypatch.setenv("LLM_THINKING", "disabled")
    monkeypatch.setenv("LLM_EFFORT", "low")
    m = llm.get_llm("code_generator_agent")
    assert m.thinking == {"type": "disabled"}
    assert m.output_config == {"effort": "low"}


def test_lokalny_szablon_czatu(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("LLM_MODEL", "qwen3-30b")
    monkeypatch.setenv("LOCAL_CHAT_TEMPLATE_KWARGS", '{"enable_thinking": false}')
    m = llm.get_llm("code_generator_agent")
    assert m.extra_body == {"chat_template_kwargs": {"enable_thinking": False}}
    assert llm.temperature_applied("code_generator_agent") is True


def test_log_zgodnosci_zapisuje_czy_temperatura_dziala():
    r = compliance_record(1, 0, "ensemble", None, "x = 1", None, duplicate=False,
                          temperature=0.0, mask_mode="full", temperature_applied=False)
    assert r["temperature_applied"] is False and r["temperature"] == 0.0
