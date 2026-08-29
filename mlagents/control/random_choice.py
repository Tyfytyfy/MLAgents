"""Ramię kontrolne: wybór strategii bez uczenia.

Po co. Symulacja na znanej powierzchni odpowiedzi (analysis/search_simulation.py) pokazała,
że bandyta po polach przegrywa z losowym przeszukiwaniem przy KAŻDYM budżecie na wszystkich
trzech zbiorach. To wynik z siatki, nie z działającego systemu — a różnica ma znaczenie,
bo w prawdziwym przebiegu akcję wykonuje LLM, nie deterministyczna mutacja.

To ramię pozwala sprawdzić tamten wniosek bezpośrednio. Jeśli wypadnie nie gorzej od
`thompson`, mamy dowód, że warstwa uczenia nie wnosi nic — zmierzony na systemie,
którego dotyczy teza.

Kontroler ignoruje nagrody: `update` nie robi nic. Dzięki temu jest odporny na własności
funkcji nagrody, które okazały się problematyczne (na 98 nagród użytych do uczenia 71%
było ujemnych, zakres [-1,000, +0,155] — kary saturują się, nagrody nie).
"""

import numpy as np

from mlagents.control.base import StrategyController


class RandomController(StrategyController):

    name = "random"
    contextual = False

    def __init__(self, seed: int | None = None):
        super().__init__(seed)
        self.counts = np.zeros(len(self.strategies))

    def select(self, context=None, allowed=None) -> str:
        idx = [i for i, s in enumerate(self.strategies) if allowed is None or s in allowed]
        if not idx:
            idx = list(range(len(self.strategies)))
        chosen = int(self.rng.choice(idx))
        self.counts[chosen] += 1
        return self.strategies[chosen]

    def update(self, strategy: str, reward: float, context=None) -> None:
        """Celowo puste — to jest ramię bez uczenia."""
        return

    def to_dict(self) -> dict:
        return {"controller": self.name, "counts": self.counts.tolist()}

    def from_dict(self, d: dict) -> None:
        if "counts" in d:
            self.counts = np.array(d["counts"], dtype=float)

    def snapshot(self) -> dict:
        total = max(self.counts.sum(), 1.0)
        return {"share": {s: float(self.counts[i] / total)
                          for i, s in enumerate(self.strategies)}}
