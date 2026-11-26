"""Fabryka modelu językowego: jedno miejsce zamiast jedenastu, konfiguracja per rola.

Każdy z 11 agentów tworzył `ChatOpenAI(model="gpt-4o")` z zaszytą nazwą. Nie dało się ani
zmienić modelu, ani puścić części przepływu lokalnie, ani porównać dostawców.

Konfiguracja per ROLA, bo zadania są nierówne. Wykrycie kolumny celu to strukturalna
ekstrakcja z krótkim JSON-em na wyjściu — model 4B to obsłuży. Generowanie kodu to
kilkadziesiąt linii Pythona, gdzie literówka kosztuje iterację. Zmierzone: pętla
generująca kod na `qwen3.5:4b` dała 0 udanych iteracji, a ramię surogatowe — wynik
identyczny z `gpt-4o`.

Trzej dostawcy, ta sama nazwa roli:

    openai      gpt-4o, gpt-4o-mini, ...
    anthropic   claude-haiku-5-5, claude-sonnet-5-5, claude-opus-5-5
    ollama      model lokalny przez API zgodne z OpenAI

Zmienne środowiskowe:

    LLM_PROVIDER          openai (domyślnie) | anthropic | ollama
    LLM_MODEL             domyślny model dla wszystkich ról
    LLM_MODEL_<ROLA>      nadpisanie dla jednej roli, z opcjonalnym przedrostkiem
                          dostawcy: `anthropic:claude-opus-5`, `ollama:qwen3.5:4b`
    CLAUDE_API_KEY        klucz Anthropic (albo standardowe ANTHROPIC_API_KEY)
    OLLAMA_BASE_URL       domyślnie http://localhost:11434/v1 (także vLLM: http://vllm:8000/v1)
    LOCAL_REASONING_EFFORT  tryb rozumowania modelu lokalnego (domyślnie none)
    MLAGENTS_LOCAL_ONLY   1 = błąd przy każdej roli, która nie idzie do modelu lokalnego
    LLM_MAX_TOKENS        limit wyjścia dla Anthropic (domyślnie 16000)
    LLM_THINKING          Anthropic: adaptive | disabled | between_tools (puste = domyślne)
    LLM_EFFORT            Anthropic: low | medium | high | xhigh | max (puste = domyślne)
    MLAGENTS_BUDGET_USD   limit wydatków na Anthropic; bez niego model się nie zbuduje
    MLAGENTS_SPEND_LEDGER księga wydatków (domyślnie results/anthropic_spend.jsonl)
    LOCAL_CHAT_TEMPLATE_KWARGS  JSON dla serwera lokalnego, np. {"enable_thinking": false}
                          (llama.cpp z Qwen3 wyłącza tak rozumowanie; reasoning_effort ignoruje)

Przykład — analiza na Claude, generowanie kodu na GPT, sonda lokalnie:

    LLM_PROVIDER=anthropic
    LLM_MODEL=claude-opus-5
    LLM_MODEL_CODE_GENERATOR_AGENT=openai:gpt-4o
    LLM_MODEL_TARGET_AGENT=ollama:qwen3.5:4b
"""

import json
import os

DEFAULT_MODEL = "gpt-4o"
DEFAULT_OLLAMA_URL = "http://localhost:11434/v1"
DEFAULT_MAX_TOKENS = 16000

PREFIXES = {"ollama:": "ollama", "anthropic:": "anthropic", "claude:": "anthropic",
            "openai:": "openai"}

# Modele Anthropic, ktore ODRZUCAJA `temperature` bledem 400 ("temperature is deprecated
# for this model"). Sprawdzone empirycznie na claude-opus-5; Haiku 5.5 i Sonnet 5.5 wedlug
# dokumentacji Claude API odrzucaja kazda wartosc inna niz domyslna. Przedrostki obejmuja
# tez wersje 5.5 (claude-opus-5-5 zaczyna sie od claude-opus-5). Fabryka domyslnie podaje
# temperature=0, wiec bez tej listy kazde wywolanie konczyloby sie bledem.
# SKUTEK DLA BADAN: na tych modelach temperatury generatora nie da sie ustawic, wiec
# dekodowanie nie jest zachlanne - log zgodnosci zapisuje to jako temperature_applied=False.
NO_TEMPERATURE = ("claude-opus-5", "claude-opus-4-8", "claude-opus-4-7",
                  "claude-sonnet-5", "claude-haiku-5", "claude-fable-5", "claude-mythos-5")


def _provider_and_model(role: str | None) -> tuple[str, str]:
    raw = None
    if role:
        raw = os.getenv(f"LLM_MODEL_{role.upper()}")
    if not raw:
        raw = os.getenv("LLM_MODEL")

    for prefix, provider in PREFIXES.items():
        if raw and raw.startswith(prefix):
            return provider, raw[len(prefix):]

    provider = os.getenv("LLM_PROVIDER", "openai").lower()
    if not raw:
        raw = DEFAULT_MODEL if provider == "openai" else ""
    return provider, raw


def _anthropic_key() -> str | None:
    """Anthropic SDK czyta ANTHROPIC_API_KEY; w tym projekcie klucz stoi pod CLAUDE_API_KEY."""
    return os.getenv("ANTHROPIC_API_KEY") or os.getenv("CLAUDE_API_KEY")


# Role uzywane w przeplywie - do raportu paid_roles() przed startem badania.
ROLES = ("code_execution_agent", "code_generator_agent", "data_agent", "debugger_agent",
         "expand_space", "explanation_agent", "feature_agent", "improvement_agent",
         "question_generation_agent", "search_validator_agent", "target_agent", "validation_agent")


def local_only() -> bool:
    """MLAGENTS_LOCAL_ONLY=1: wolno uzyc tylko lokalnego serwera (ollama/vLLM).

    Bezpiecznik kosztow na serwerze badan. Sama LLM_PROVIDER=ollama nie wystarcza, bo
    nadpisanie jednej roli (LLM_MODEL_<ROLA>=openai:...) ja omija.
    """
    return os.getenv("MLAGENTS_LOCAL_ONLY", "").strip().lower() in ("1", "true", "yes")


def paid_roles(roles=ROLES) -> dict[str, str]:
    """Role, ktore przy obecnej konfiguracji poszlyby do platnego dostawcy."""
    out = {}
    for r in roles:
        provider, _ = _provider_and_model(r)
        if provider != "ollama":
            out[r] = provider
    return out


_CALLS: dict[tuple[str, str], int] = {}


def _all_roles_sampling(role: str | None, temperature: float, seed: int | None):
    """MLAGENTS_ALL_TEMPERATURE / MLAGENTS_SEED_BASE: ta sama temperatura we wszystkich rolach.

    Domyślnie temperaturę >0 i ziarno dostaje tylko generator kodu, a role analizy idą z T = 0,
    więc kolejne powtórki dają identyczny plan (144 z 144 przebiegów Z4: jeden plan na zbiór).
    Bez tych zmiennych zachowanie się nie zmienia.
    """
    raw = os.getenv("MLAGENTS_ALL_TEMPERATURE", "").strip()
    if raw:
        temperature = float(raw)
    base = os.getenv("MLAGENTS_SEED_BASE", "").strip()
    if base and seed is None:
        import hashlib
        key = (base, role or "")
        _CALLS[key] = _CALLS.get(key, 0) + 1
        seed = int(hashlib.sha256(f"{base}|{role}|{_CALLS[key]}".encode()).hexdigest()[:8], 16) % 2**31
    return temperature, seed


def get_llm(role: str | None = None, temperature: float = 0.0, seed: int | None = None):
    """`seed` trafia tylko do modeli zgodnych z OpenAI (ollama, openai); Anthropic go nie ma."""
    provider, model = _provider_and_model(role)
    if local_only() and provider != "ollama":
        raise RuntimeError(f"MLAGENTS_LOCAL_ONLY=1, a rola '{role}' wskazuje dostawce "
                           f"'{provider}' (model '{model}'). Na serwerze badan wolno uzyc tylko "
                           f"lokalnego modelu - sprawdz LLM_PROVIDER i LLM_MODEL_{(role or '').upper()}.")

    temperature, seed = _all_roles_sampling(role, temperature, seed)

    if provider == "anthropic":
        from mlagents.llm_anthropic import build_anthropic
        return build_anthropic(model or "claude-haiku-5-5", temperature,
                               api_key=_anthropic_key(),
                               max_tokens=int(os.getenv("LLM_MAX_TOKENS", DEFAULT_MAX_TOKENS)),
                               no_temperature=NO_TEMPERATURE, role=role,
                               thinking=os.getenv("LLM_THINKING") or None,
                               effort=os.getenv("LLM_EFFORT") or None)

    from langchain_openai import ChatOpenAI
    from mlagents.llm_events import callbacks_for
    events = callbacks_for(role, model or DEFAULT_MODEL, temperature, seed)
    if provider == "ollama":
        # Modele rozumujace (qwen3.x) generuja lancuch mysli do osobnego pola, a tresc
        # odpowiedzi zostaje pusta, jesli limit tokenow wyczerpie sie w trakcie. Zmierzone
        # na qwen3.5:4b: 132 s i pusta odpowiedz przy rozumowaniu wlaczonym, 7 tokenow
        # i poprawny JSON przy wylaczonym.
        extra = {"callbacks": events} if events else {}
        szablon = os.getenv("LOCAL_CHAT_TEMPLATE_KWARGS", "").strip()
        if szablon:
            extra.setdefault("extra_body", {})["chat_template_kwargs"] = json.loads(szablon)
        if seed is not None:
            extra["seed"] = seed
        # bez limitu zapetlona odpowiedz kosztuje 3 x 600 s; puste zmienne = zachowanie jak dotad
        if os.getenv("LOCAL_MAX_TOKENS", "").strip():
            # langchain wysyła max_completion_tokens; starsze serwery zgodne z OpenAI czytają tylko max_tokens,
            # więc limit idzie w obu polach (działanie sprawdza pilotaż: finish_reason "length" w zdarzeniach)
            extra["max_tokens"] = int(os.environ["LOCAL_MAX_TOKENS"])
            extra.setdefault("extra_body", {})["max_tokens"] = int(os.environ["LOCAL_MAX_TOKENS"])
        if os.getenv("LOCAL_MAX_RETRIES", "").strip():
            extra["max_retries"] = int(os.environ["LOCAL_MAX_RETRIES"])
        return ChatOpenAI(model=model, temperature=temperature,
                          base_url=os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_URL),
                          api_key=os.getenv("OLLAMA_API_KEY", "ollama"), timeout=600,
                          reasoning_effort=os.getenv("LOCAL_REASONING_EFFORT", "none"), **extra)

    return ChatOpenAI(model=model or DEFAULT_MODEL, temperature=temperature,
                      **({"seed": seed} if seed is not None else {}))


def temperature_applied(role: str | None = None) -> bool:
    """Czy temperatura z fabryki faktycznie trafia do modelu tej roli."""
    provider, model = _provider_and_model(role)
    if provider != "anthropic":
        return True
    from mlagents.llm_anthropic import temperature_applied as ta
    return ta(model or "claude-haiku-5-5", NO_TEMPERATURE)


def generator_temperature(state: dict) -> float:
    """Temperatura generatora kodu ze stanu przebiegu; domyslnie 0,0 jak dotad.

    Typ kanalu (F0 czy F1, docs/czytaj/14 §8) moze byc artefaktem dekodowania zachlannego,
    wiec temperatura jest parametrem badania K1a i trafia do logu zgodnosci.
    """
    t = state.get("generator_temperature")
    t = 0.0 if t is None else float(t)
    if t < 0:
        raise ValueError(f"Temperatura generatora nie moze byc ujemna: {t}")
    return t


# Ponowna proba po duplikacie (--executor-fixes) idzie z ta temperatura. Przy T=0 ten sam
# prompt daje ten sam kod, wiec p z Tw.2 moze wynosic dokladnie 0 (stan pochlaniajacy);
# przy T>0 kazdy ciag tokenow ma dodatnie prawdopodobienstwo. Pierwsza proba w iteracji
# zostaje na temperaturze badania, wiec porownywalnosc z poprzednimi przebiegami jest zachowana.
RETRY_TEMPERATURE = 0.7


def _last_execution_status(state: dict) -> str | None:
    for m in reversed(state.get("messages") or []):
        d = m.additional_kwargs if hasattr(m, "additional_kwargs") else (m if isinstance(m, dict) else {})
        if d.get("type") == "code_execution":
            return d.get("execution_status")
    return None


def sampling_seed(state: dict, retry: bool) -> int:
    """Ziarno probkowania zalezne od (ziarno przebiegu, iteracja, nr zamowienia w powtorce, proba).

    Stale ziarno zrobiloby z probkowania znow deterministyczna funkcje promptu - jak T=0.
    `replay_index` rozroznia zamowienia z tego samego zamrozonego stanu (zadanie 0.5).
    """
    run = int(state.get("controller_seed") or 0)
    it = int(state.get("iteration_count") or 0)
    replay = int(state.get("replay_index") or 0)
    return (run * 1_000_003 + it * 7919 + replay * 104_729 + int(retry)) % 2**31


def generation_params(state: dict) -> tuple[float, int | None]:
    """(temperatura, ziarno) dla tej generacji.

    Ponowna proba po duplikacie (--executor-fixes) probkuje z RETRY_TEMPERATURE. Przy T>0
    kazda generacja dostaje ziarno, wiec przebieg i powtorka sa odtwarzalne. Funkcja czysta
    od stanu wejsciowego, wiec generator i log zgodnosci (wolany przez wykonawce przed
    dopisaniem nowej wiadomosci) widza te same wartosci.
    """
    t = generator_temperature(state)
    if state.get("executor_fixes") and _last_execution_status(state) == "duplicate_retry":
        return max(t, RETRY_TEMPERATURE), sampling_seed(state, retry=True)
    return t, (sampling_seed(state, retry=False) if t > 0 else None)


def describe(role: str | None = None) -> str:
    provider, model = _provider_and_model(role)
    gdzie = {"ollama": "lokalnie", "anthropic": "Anthropic", "openai": "OpenAI"}
    return f"{model or DEFAULT_MODEL} @ {gdzie.get(provider, provider)}"


def available() -> dict:
    """Czy klucze potrzebne dla skonfigurowanych dostawcow sa obecne."""
    return {"openai": bool(os.getenv("OPENAI_API_KEY")),
            "anthropic": bool(_anthropic_key()),
            "ollama": bool(os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_URL))}
