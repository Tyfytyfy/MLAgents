"""Rejestr narzędzi: jedno miejsce, w którym narzędzie ma nazwę, schemat i funkcję.

Narzędzie to funkcja `fn(state, **args) -> str`. Dostaje stan grafu, bo prawie każde
potrzebuje ścieżki do danych, bieżącego kodu albo dziennika prób. Zwraca tekst, bo
wynik trafia z powrotem do promptu.

Schemat argumentów jest w formacie funkcji OpenAI, więc ten sam rejestr działa
z `gpt-4o` i z modelem lokalnym przez Ollamę.
"""

from dataclasses import dataclass, field
from typing import Callable


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict                      # JSON Schema argumentów
    fn: Callable                          # fn(state, **args) -> str
    timeout: float = 120.0
    required: list[str] = field(default_factory=list)

    def schema(self) -> dict:
        return {"type": "function",
                "function": {"name": self.name, "description": self.description,
                             "parameters": {"type": "object", "properties": self.parameters,
                                            "required": self.required}}}


_REGISTRY: dict[str, Tool] = {}


def register(tool: Tool) -> Tool:
    _REGISTRY[tool.name] = tool
    return tool


def get(name: str) -> Tool:
    if name not in _REGISTRY:
        raise KeyError(f"nieznane narzędzie '{name}'; dostępne: {sorted(_REGISTRY)}")
    return _REGISTRY[name]


def select(names: list[str]) -> list[Tool]:
    """Podzbiór dla agenta. Każdy agent dostaje tylko to, czego potrzebuje do decyzji."""
    return [get(n) for n in names]


def schemas(names: list[str]) -> list[dict]:
    return [t.schema() for t in select(names)]


def all_names() -> list[str]:
    return sorted(_REGISTRY)
