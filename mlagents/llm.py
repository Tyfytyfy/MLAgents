"""Wybór modelu językowego — jedno miejsce zamiast jedenastu.

Dotad kazdy agent tworzyl `ChatOpenAI(model="gpt-4o")` z zaszyta nazwa. Przez to nie
dalo sie ani zmienic modelu, ani puscic czesci przeplywu lokalnie.

Konfiguracja per ROLA, bo zadania sa nierowne. Wykrycie kolumny celu i profil danych to
strukturalna ekstrakcja z krotkiego JSON-a na wyjsciu — model 4B to obsluzy. Generowanie
kodu to kilkadziesiat linii Pythona, gdzie jedna literowka kosztuje iteracje.

Zmierzone zapotrzebowanie ramienia surogatowego: LLM potrzebny jest wylacznie w
`target_agent` (kolumna celu, metryka, kierunek), a `data_agent` zasila jego prompt.
Reszta petli dziala bez modelu.

Zmienne srodowiskowe:

    LLM_PROVIDER          openai (domyslnie) albo ollama
    LLM_MODEL             domyslny model dla wszystkich rol
    OLLAMA_BASE_URL       domyslnie http://localhost:11434/v1
    LLM_MODEL_<ROLA>      nadpisanie dla jednej roli, np. LLM_MODEL_DATA_AGENT

Przyklad — SMAC lokalnie, generowanie kodu na OpenAI:

    LLM_PROVIDER=openai
    LLM_MODEL=gpt-4o
    LLM_MODEL_DATA_AGENT=ollama:qwen3.5:4b
    LLM_MODEL_TARGET_AGENT=ollama:qwen3.5:4b
"""

import os

DEFAULT_MODEL = "gpt-4o"
DEFAULT_OLLAMA_URL = "http://localhost:11434/v1"
OLLAMA_PREFIX = "ollama:"


def _resolve(role: str | None) -> tuple[str, str | None]:
    """(nazwa_modelu, adres_bazowy). Adres None oznacza OpenAI."""
    if role:
        override = os.getenv(f"LLM_MODEL_{role.upper()}")
        if override:
            if override.startswith(OLLAMA_PREFIX):
                return override[len(OLLAMA_PREFIX):], os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_URL)
            return override, None

    model = os.getenv("LLM_MODEL", DEFAULT_MODEL)
    if os.getenv("LLM_PROVIDER", "openai").lower() == "ollama":
        return model, os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_URL)
    if model.startswith(OLLAMA_PREFIX):
        return model[len(OLLAMA_PREFIX):], os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_URL)
    return model, None


def get_llm(role: str | None = None, temperature: float = 0.0):
    """Model dla danej roli. Ollama wystawia API zgodne z OpenAI, wiec klasa jest ta sama."""
    from langchain_openai import ChatOpenAI
    model, base_url = _resolve(role)
    if base_url:
        # Modele rozumujace (qwen3.x) domyslnie generuja lancuch mysli do pola `reasoning`,
        # a `content` zostaje puste, jesli limit tokenow wyczerpie sie w trakcie. Zmierzone
        # na qwen3.5:4b: 132 s i pusta odpowiedz przy rozumowaniu wlaczonym, 7 tokenow
        # i poprawny JSON przy wylaczonym. Nasze role to strukturalna ekstrakcja, wiec
        # lancuch mysli nie jest do niczego potrzebny.
        return ChatOpenAI(model=model, temperature=temperature, base_url=base_url,
                          api_key=os.getenv("OLLAMA_API_KEY", "ollama"), timeout=600,
                          reasoning_effort=os.getenv("LOCAL_REASONING_EFFORT", "none"))
    return ChatOpenAI(model=model, temperature=temperature)


def describe(role: str | None = None) -> str:
    model, base_url = _resolve(role)
    return f"{model} @ {'lokalnie' if base_url else 'OpenAI'}"
