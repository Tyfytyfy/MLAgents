"""Klient Anthropic dopasowany do reszty systemu.

Dwie rzeczy roznia `ChatAnthropic` od `ChatOpenAI` na tyle, ze bez adaptacji wszystkie
11 agentow by sie wywrocilo:

1. `temperature` jest ODRZUCANE bledem 400 na Opus 5 i pokrewnych ("temperature is
   deprecated for this model"). Fabryka podaje temperature=0 wszedzie, wiec parametr
   trzeba pominac dla tych modeli.

2. Odpowiedz wraca jako LISTA BLOKOW (`thinking` + `text`), bo myslenie jest na Opus 5
   wlaczone domyslnie. Agenty robia `response.content` i parsuja z tego JSON — dostalyby
   liste zamiast napisu. Tutaj `content` jest splaszczane do tekstu, a bloki myslenia
   zachowane w `additional_kwargs`, zeby nic nie zginelo.

Wywolania narzedzi (`tool_calls`) przechodza nietkniete — petla narzedziowa czyta je
z osobnego pola, wiec splaszczenie tresci jej nie dotyka.

3. Kazde wywolanie przechodzi przez licznik wydatkow (`mlagents/llm_budget.py`): przed
   wywolaniem sprawdzenie limitu, po nim zapis kosztu. `bind_tools` i
   `with_structured_output` wolaja `invoke` tego obiektu, wiec tez sa liczone.
"""

from langchain_anthropic import ChatAnthropic

from mlagents import llm_budget


class ChatAnthropicText(ChatAnthropic):
    """ChatAnthropic, ktory zwraca `content` jako tekst, nie liste blokow, i liczy koszt."""

    budget_role: str | None = None

    def _normalize(self, message):
        if isinstance(getattr(message, "content", None), list):
            blocks = message.content
            thinking = [b for b in blocks if isinstance(b, dict) and b.get("type") == "thinking"]
            # `message.text` bywa wlasciwoscia, metoda albo obiektem TextAccessor zaleznie
            # od wersji langchain-core. Agenty robia `result.split("```json")`, wiec musi to
            # byc prawdziwy napis, nie obiekt, ktory tylko udaje napis w repr.
            text = None
            try:
                # str() na wlasciwosci - wywolanie .text() jest w nowszych wersjach
                # przestarzale i wypisuje ostrzezenie przy kazdej odpowiedzi.
                text = str(message.text)
            except Exception:
                text = None
            if not text:
                text = "".join(b.get("text", "") for b in blocks
                               if isinstance(b, dict) and b.get("type") == "text")
            message.additional_kwargs = {**(message.additional_kwargs or {}),
                                         "content_blocks": blocks}
            if thinking:
                message.additional_kwargs["thinking_blocks"] = thinking
            message.content = text
        return message

    def _record(self, message):
        llm_budget.record(self.model, getattr(message, "usage_metadata", None), self.budget_role)
        return message

    def invoke(self, *args, **kwargs):
        llm_budget.check(self.model)
        return self._normalize(self._record(super().invoke(*args, **kwargs)))

    async def ainvoke(self, *args, **kwargs):
        llm_budget.check(self.model)
        return self._normalize(self._record(await super().ainvoke(*args, **kwargs)))

    def stream(self, *args, **kwargs):
        raise NotImplementedError("stream() omija licznik wydatkow; uzyj invoke().")

    async def astream(self, *args, **kwargs):
        raise NotImplementedError("astream() omija licznik wydatkow; uzyj ainvoke().")


def temperature_applied(model: str, no_temperature: tuple[str, ...]) -> bool:
    return not any(model.startswith(p) for p in no_temperature)


def build_anthropic(model: str, temperature: float, api_key: str | None,
                    max_tokens: int, no_temperature: tuple[str, ...], role: str | None = None,
                    thinking: str | None = None, effort: str | None = None):
    """`thinking`: adaptive | disabled | between_tools (Sonnet 5.5 nie przyjmuje disabled);
    `effort`: low | medium | high | xhigh | max. Puste = domyslne modelu."""
    llm_budget.check(model)                  # bez limitu i bez ceny model sie nie zbuduje
    kwargs = {"model": model, "max_tokens": max_tokens, "timeout": 600, "budget_role": role}
    if api_key:
        kwargs["api_key"] = api_key
    if temperature_applied(model, no_temperature):
        kwargs["temperature"] = temperature
    if thinking:
        kwargs["thinking"] = {"type": thinking}
    if effort:
        kwargs["output_config"] = {"effort": effort}
    return ChatAnthropicText(**kwargs)
