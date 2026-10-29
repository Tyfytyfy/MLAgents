"""Kontrolery pętli poprawy — rejestr i fabryka.

    from mlagents.control import get_controller
    ctrl = get_controller("lints", seed=0)
"""

import inspect

from mlagents.control.base import STRATEGIES, RUN_STATE_FEATURE_NAMES, StrategyController
from mlagents.control.context import CONTEXT_DIM, CONTEXT_FEATURE_NAMES, build_context
from mlagents.control.lints import LinTSController
from mlagents.control.random_choice import RandomController
from mlagents.control.thompson import ThompsonController

CONTROLLERS = {
    ThompsonController.name: ThompsonController,
    LinTSController.name: LinTSController,
    RandomController.name: RandomController,
}


def get_controller(name: str, seed: int | None = None, state: dict | None = None,
                   coverage: bool = False, reward_scale: str = "signed",
                   eta: float | None = None, bernoulli: bool = False) -> StrategyController:
    if name not in CONTROLLERS:
        raise ValueError(f"Nieznany kontroler '{name}'. Dostępne: {sorted(CONTROLLERS)}")
    wspolne = {"coverage": coverage, "reward_scale": reward_scale, "bernoulli": bernoulli}
    if eta is not None:
        wspolne["eta"] = float(eta)
    # Sterownik dostaje tylko argumenty, ktore przyjmuje (random i lints nie maja fazy
    # pokrycia, skali nagrody ani bernoullizacji). Wczesniej proby z lapaniem TypeError:
    # blad wewnatrz konstruktora Thompsona po cichu gubil eta i reszte flag.
    przyjmuje = inspect.signature(CONTROLLERS[name].__init__).parameters
    ctrl = CONTROLLERS[name](seed=seed, **{k: v for k, v in wspolne.items() if k in przyjmuje})
    if state:
        ctrl.from_dict(state)
    return ctrl


__all__ = ["get_controller", "CONTROLLERS", "STRATEGIES", "StrategyController",
           "build_context", "CONTEXT_DIM", "CONTEXT_FEATURE_NAMES", "RUN_STATE_FEATURE_NAMES"]
