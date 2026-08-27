"""Kontekstowy Thompson Sampling (LinTS, wariant disjoint).

Dla każdej strategii a utrzymywana jest bayesowska regresja liniowa nagrody
na wektorze kontekstu x:

    A_a = lambda*I + sum x x^T        b_a = sum r*x
    mu_a = A_a^-1 b_a                 Cov_a = v^2 * A_a^-1

Wybór: losujemy theta_a ~ N(mu_a, Cov_a) dla każdej strategii i bierzemy
argmax x^T theta_a. Eksploracja bierze się z niepewności posterioru, tak samo
jak w bezkontekstowym TS — różnica polega na tym, że niepewność jest teraz
zależna od tego, jak często dany kontekst był już widziany.

Kontekst = metacechy zbioru (mlagents.meta.features) + stan przebiegu
(mlagents.control.base.RUN_STATE_FEATURE_NAMES) + wyraz wolny.

Stan (A, b) jest dzielony między zbiorami w obrębie jednego ramienia eksperymentu —
to jest właśnie ten element, którego brakuje bezkontekstowemu TS, resetowanemu
dla każdego zbioru od nowa.
"""

import numpy as np

from mlagents.control.base import StrategyController


class LinTSController(StrategyController):

    name = "lints"
    contextual = True

    def __init__(self, seed: int | None = None, dim: int | None = None,
                 lambda_reg: float = 1.0, v: float = 0.25):
        super().__init__(seed)
        self.lambda_reg = float(lambda_reg)
        self.v = float(v)            # skala eksploracji; v=0 -> zachłanny wybór
        self.dim = dim
        self.A: list[np.ndarray] = []
        self.b: list[np.ndarray] = []
        if dim:
            self._init_arms(dim)

    def _init_arms(self, dim: int) -> None:
        self.dim = int(dim)
        k = len(self.strategies)
        self.A = [np.eye(self.dim) * self.lambda_reg for _ in range(k)]
        self.b = [np.zeros(self.dim) for _ in range(k)]

    def _ensure(self, context: np.ndarray) -> np.ndarray:
        x = np.asarray(context, dtype=float).ravel()
        if not self.A or self.dim != x.size:
            self._init_arms(x.size)
        return x

    def select(self, context: np.ndarray | None = None, allowed=None) -> str:
        idx = [i for i, s in enumerate(self.strategies) if allowed is None or s in allowed]
        if not idx:
            idx = list(range(len(self.strategies)))

        if context is None:
            # Bez kontekstu LinTS nie ma przewagi — losujemy jednostajnie zamiast udawać.
            return self.strategies[idx[int(self.rng.randint(len(idx)))]]

        x = self._ensure(context)
        scores = []
        for i in idx:
            A_inv = np.linalg.inv(self.A[i])
            mu = A_inv @ self.b[i]
            cov = (self.v ** 2) * A_inv
            # symetryzacja chroni przed drobnymi błędami numerycznymi przy odwracaniu
            cov = (cov + cov.T) / 2
            try:
                theta = self.rng.multivariate_normal(mu, cov)
            except np.linalg.LinAlgError:
                theta = mu
            scores.append(float(x @ theta))
        return self.strategies[idx[int(np.argmax(scores))]]

    def update(self, strategy: str, reward: float, context: np.ndarray | None = None) -> None:
        if strategy not in self.strategies or context is None:
            return
        x = self._ensure(context)
        i = self.strategies.index(strategy)
        self.A[i] += np.outer(x, x)
        self.b[i] += float(reward) * x

    def to_dict(self) -> dict:
        return {
            "controller": self.name,
            "dim": self.dim,
            "lambda_reg": self.lambda_reg,
            "v": self.v,
            "A": [m.tolist() for m in self.A],
            "b": [v.tolist() for v in self.b],
        }

    def from_dict(self, d: dict) -> None:
        if not d.get("A"):
            return
        self.dim = d.get("dim")
        self.lambda_reg = float(d.get("lambda_reg", self.lambda_reg))
        self.v = float(d.get("v", self.v))
        self.A = [np.array(m, dtype=float) for m in d["A"]]
        self.b = [np.array(v, dtype=float) for v in d["b"]]

    def snapshot(self) -> dict:
        """Oszacowanie theta na strategię — to jest materiał na analizę jakościową z B3."""
        if not self.A:
            return {}
        return {
            "theta": {s: (np.linalg.inv(self.A[i]) @ self.b[i]).round(4).tolist()
                      for i, s in enumerate(self.strategies)},
            "n_updates": {s: float(np.trace(self.A[i]) - self.lambda_reg * self.dim)
                          for i, s in enumerate(self.strategies)},
        }
