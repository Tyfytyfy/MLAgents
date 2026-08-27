"""Bezkontekstowy Thompson Sampling — baseline, zachowanie identyczne z pracą mgr.

Różnica wobec mlagents/utils/thompson_bandit.py jest wyłącznie techniczna: dołożony
własny generator losowy (żeby przebiegi dało się powtórzyć przez seed) oraz interfejs
StrategyController. Reguła aktualizacji i mapowanie nagrody na [0,1] są te same.
"""

import numpy as np

from mlagents.control.base import StrategyController


class ThompsonController(StrategyController):

    name = "thompson"
    contextual = False

    def __init__(self, seed: int | None = None):
        super().__init__(seed)
        k = len(self.strategies)
        self.alpha = np.ones(k)
        self.beta = np.ones(k)

    def select(self, context=None, allowed=None) -> str:
        idx = [i for i, s in enumerate(self.strategies) if allowed is None or s in allowed]
        if not idx:
            idx = list(range(len(self.strategies)))
        samples = [self.rng.beta(self.alpha[i], self.beta[i]) for i in idx]
        return self.strategies[idx[int(np.argmax(samples))]]

    def update(self, strategy: str, reward: float, context=None) -> None:
        if strategy not in self.strategies:
            return
        i = self.strategies.index(strategy)
        normalized = (reward + 1) / 2          # [-1,1] -> [0,1]
        self.alpha[i] += normalized
        self.beta[i] += (1 - normalized)

    def to_dict(self) -> dict:
        return {"controller": self.name, "alpha": self.alpha.tolist(), "beta": self.beta.tolist()}

    def from_dict(self, d: dict) -> None:
        if "alpha" in d:
            self.alpha = np.array(d["alpha"], dtype=float)
        if "beta" in d:
            self.beta = np.array(d["beta"], dtype=float)

    def snapshot(self) -> dict:
        return {
            "posterior_mean": {s: float(self.alpha[i] / (self.alpha[i] + self.beta[i]))
                               for i, s in enumerate(self.strategies)},
        }
