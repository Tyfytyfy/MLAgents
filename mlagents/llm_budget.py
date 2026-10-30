"""Licznik wydatkow na API Anthropic z twardym limitem.

Mamy 200 $ kredytu i ani jednego pomiaru, ile tokenow zuzywa iteracja petli (`total_tokens`
w stanie liczy tylko dwa agenty). Dlatego koszt mierzymy na zywo i przerywamy przed
przekroczeniem limitu, zamiast szacowac z gory.

- Limit: MLAGENTS_BUDGET_USD. **Bez niego model Anthropic sie nie zbuduje** - wydatek musi
  byc swiadoma decyzja, a nie domyslna wartoscia.
- Ksiega: MLAGENTS_SPEND_LEDGER (domyslnie results/anthropic_spend.jsonl), jeden wiersz na
  wywolanie. Suma jest wspolna dla wszystkich przebiegow, wiec kolejne uruchomienia nie
  zaczynaja od zera.
- Sprawdzenie PRZED wywolaniem: gdy wydano juz >= limit, wywolanie nie wychodzi. Jedno
  wywolanie moze wiec przekroczyc limit o swoj koszt; przy Haiku 5.5 to ulamki centa.

Ceny w USD za milion tokenow, z dokumentacji Claude API (stan z 6.10.2026). Model spoza
tabeli jest odrzucany - bez ceny nie da sie pilnowac limitu.
"""

import json
import os
import time
from pathlib import Path

# model: (wejscie, wyjscie) w USD / 1M tokenow; Haiku 5.5 drozeje powyzej 100K tokenow promptu
PRICES = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-sonnet-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
    "claude-opus-5": (5.00, 25.00),
}
LONG_PROMPT = {"claude-haiku-5-5": (100_000, (0.50, 2.50))}
CACHE_READ = 0.1      # odczyt z cache: ulamek ceny wejscia
CACHE_WRITE = 1.25    # zapis do cache (TTL 5 min): wielokrotnosc ceny wejscia

DEFAULT_LEDGER = "results/anthropic_spend.jsonl"


class BudgetExceeded(RuntimeError):
    pass


def budget_usd() -> float | None:
    raw = os.getenv("MLAGENTS_BUDGET_USD", "").strip()
    return float(raw) if raw else None


def ledger_path() -> Path:
    return Path(os.getenv("MLAGENTS_SPEND_LEDGER", DEFAULT_LEDGER))


def price(model: str, prompt_tokens: int = 0) -> tuple[float, float]:
    if model not in PRICES:
        raise BudgetExceeded(f"Brak ceny dla modelu '{model}' w mlagents/llm_budget.py - "
                             f"bez niej nie da sie pilnowac limitu. Dopisz cene ze zrodla.")
    prog = LONG_PROMPT.get(model)
    if prog and prompt_tokens > prog[0]:
        return prog[1]
    return PRICES[model]


def cost_usd(model: str, usage: dict) -> float:
    """Koszt jednego wywolania z `usage_metadata` langchain.

    W langchain `input_tokens` obejmuje tez tokeny z cache; rozbicie jest w
    `input_token_details` (cache_read, cache_creation).
    """
    det = usage.get("input_token_details") or {}
    czyt = int(det.get("cache_read") or 0)
    zapis = int(det.get("cache_creation") or 0)
    wej = int(usage.get("input_tokens") or 0)
    wyj = int(usage.get("output_tokens") or 0)
    p_in, p_out = price(model, wej)
    zwykle = max(wej - czyt - zapis, 0)
    return (zwykle * p_in + czyt * p_in * CACHE_READ + zapis * p_in * CACHE_WRITE
            + wyj * p_out) / 1e6


def spent_usd(path: Path | None = None) -> float:
    path = path or ledger_path()
    if not path.exists():
        return 0.0
    suma = 0.0
    with open(path, encoding="utf-8") as f:
        for linia in f:
            if linia.strip():
                suma += json.loads(linia)["usd"]
    return suma


def check(model: str) -> None:
    """Przed wywolaniem: odmowa, gdy limit nie jest ustawiony albo jest juz wyczerpany."""
    limit = budget_usd()
    if limit is None:
        raise BudgetExceeded("Ustaw MLAGENTS_BUDGET_USD (limit wydatkow w USD), zanim uzyjesz "
                             "modelu Anthropic.")
    price(model)                                  # model bez ceny odpada od razu
    wydane = spent_usd()
    if wydane >= limit:
        raise BudgetExceeded(f"Limit wyczerpany: wydano {wydane:.4f} $ z {limit:.2f} $ "
                             f"(ksiega {ledger_path()}).")


def record(model: str, usage: dict | None, role: str | None = None) -> float:
    """Po wywolaniu: dopisuje koszt do ksiegi i zwraca go."""
    usage = usage or {}
    usd = cost_usd(model, usage)
    path = ledger_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    det = usage.get("input_token_details") or {}
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps({
            "ts": time.time(), "model": model, "role": role,
            "input": int(usage.get("input_tokens") or 0),
            "output": int(usage.get("output_tokens") or 0),
            "cache_read": int(det.get("cache_read") or 0),
            "cache_creation": int(det.get("cache_creation") or 0),
            "usd": usd,
        }) + "\n")
    return usd
