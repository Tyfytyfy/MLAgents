"""Kontrolery pętli poprawy — rejestr i fabryka.

    from mlagents.control import get_controller
    ctrl = get_controller("lints", seed=0)
"""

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
                   eta: float | None = None) -> StrategyController:
    if name not in CONTROLLERS:
        raise ValueError(f"Nieznany kontroler '{name}'. Dostępne: {sorted(CONTROLLERS)}")
    wspolne = {"coverage": coverage, "reward_scale": reward_scale}
    if eta is not None:
        wspolne["eta"] = float(eta)
    for kwargs in (wspolne, {"coverage": coverage}, {}):
        try:
            ctrl = CONTROLLERS[name](seed=seed, **kwargs)
            break
        except TypeError:                 # sterowniki bez fazy pokrycia / bez skali nagrody
            continue
    if state:
        ctrl.from_dict(state)
    return ctrl


__all__ = ["get_controller", "CONTROLLERS", "STRATEGIES", "StrategyController",
           "build_context", "CONTEXT_DIM", "CONTEXT_FEATURE_NAMES", "RUN_STATE_FEATURE_NAMES"]
