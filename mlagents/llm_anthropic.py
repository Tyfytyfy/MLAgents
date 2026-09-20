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
"""

from langchain_anthropic import ChatAnthropic


class ChatAnthropicText(ChatAnthropic):
    """ChatAnthropic, ktory zwraca `content` jako tekst, nie liste blokow."""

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

    def invoke(self, *args, **kwargs):
        return self._normalize(super().invoke(*args, **kwargs))

    async def ainvoke(self, *args, **kwargs):
        return self._normalize(await super().ainvoke(*args, **kwargs))


def build_anthropic(model: str, temperature: float, api_key: str | None,
                    max_tokens: int, no_temperature: tuple[str, ...]):
    kwargs = {"model": model, "max_tokens": max_tokens, "timeout": 600}
    if api_key:
        kwargs["api_key"] = api_key
    if not any(model.startswith(p) for p in no_temperature):
        kwargs["temperature"] = temperature
    return ChatAnthropicText(**kwargs)
