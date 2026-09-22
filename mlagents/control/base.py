"""Wspólny interfejs kontrolerów pętli poprawy.

Kontroler decyduje, którą strategię poprawy uruchomić w następnej iteracji, i uczy
się na nagrodzie policzonej przez improvement_agent. Kontrolery bezkontekstowe
(Thompson Sampling) ignorują wektor kontekstu; kontekstowe (LinTS) go używają.

Stan kontrolera jest serializowalny (to_dict/from_dict), dzięki czemu może
przechodzić między iteracjami przez MLState, a między zbiorami — przez plik.
"""

from abc import ABC, abstractmethod

import numpy as np

# Pula strategii — musi się zgadzać z routingiem w workflow.route_after_improvement
# oraz z gałęziami change_focus w code_generator_agent / feature_agent.
STRATEGIES = [
    "HYPERPARAMETERS",
    "ALGORITHM_SELECTION",
    "feature_selection",
    "scaling_method",
    "encoding_method",
    "class_balancing",
    # Akcje, ktorych stala lista klas sklearn nie pokrywa. Bez nich generator moglby je
    # wykonac tylko z wlasnej inicjatywy, a zysk trafialby do przypadkowej akcji.
    "derived_features",   # nowa cecha z wyrazenia na kolumnach (FEATURE_ENGINEERING)
    "decision_rule",      # wrapper decyzyjny wokol pipeline'u: progi/priory klas
    "ensemble",           # Voting/Stacking z roznych rodzin; zmierzone: najlepsza selekcja na steel
]

# Cechy stanu przebiegu doklejane do metacech zbioru. Kolejność jest częścią kontraktu.
RUN_STATE_FEATURE_NAMES = [
    "progress",        # iteration / max_iterations
    "best_value",      # najlepsza dotąd wartość metryki głównej (0-1)
    "last_delta",      # zmiana w ostatniej iteracji wzgl. najlepszej, przycięta do [-1,1]
    "plateau",         # iteracje bez poprawy / max_iterations
    "fail_rate",       # udział nieudanych wykonań kodu
]


class StrategyController(ABC):
    """Kontroler wyboru strategii poprawy."""

    name: str = "base"
    contextual: bool = False

    def __init__(self, seed: int | None = None):
        self.strategies = list(STRATEGIES)
        self.rng = np.random.RandomState(seed)
        self.seed = seed

    @abstractmethod
    def select(self, context: np.ndarray | None = None,
               allowed: list[str] | None = None) -> str:
        """Zwraca nazwę strategii do uruchomienia w następnej iteracji.

        allowed ogranicza wybór do strategii, które na danym zbiorze mają sens
        (patrz mlagents.control.strategy_contract.available_strategies).
        """

    @abstractmethod
    def update(self, strategy: str, reward: float, context: np.ndarray | None = None) -> None:
        """Uczy kontroler na nagrodzie za wykonaną strategię."""

    @abstractmethod
    def to_dict(self) -> dict:
        """Serializuje stan (musi dać się zapisać jako JSON)."""

    # Celowo NIE abstrakcyjna: sterowniki bez posteriora (random) i kontekstowe (lints)
    # nie musza jej implementowac. Gdy byla abstrakcyjna, RandomController przestal sie
    # instancjonowac i ramie ablacyjne padalo w trakcie przebiegu.
    def apply_prior(self, prior: dict) -> None:
        """Prior per akcja (np. z dziennika przebiegow); domyslnie bez efektu."""
        return None

    def from_dict(self, d: dict) -> None:
        """Wczytuje stan zapisany przez to_dict."""

    def snapshot(self) -> dict:
        """Podgląd stanu do logów — do interpretacji polityki kontrolera (B3)."""
        return {}
