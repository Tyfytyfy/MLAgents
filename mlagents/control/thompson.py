"""Bezkontekstowy Thompson Sampling — baseline, zachowanie identyczne z pracą mgr.

Różnica wobec mlagents/utils/thompson_bandit.py jest wyłącznie techniczna: dołożony
własny generator losowy (żeby przebiegi dało się powtórzyć przez seed) oraz interfejs
StrategyController. Reguła aktualizacji i mapowanie nagrody na [0,1] są te same.
"""

import numpy as np

from mlagents.control.base import StrategyController

# Podloga eksploracji: udzial iteracji, w ktorych wybor jest jednostajny zamiast z posteriora.
# eta = 0 przywraca czysty Thompson - i wtedy dowod zbieznosci sie nie domyka, bo krok 4
# wymaga P(u_t = k* | H_t) >= delta > 0 jednostajnie po t. Zmierzone: bez podlogi
# prawdopodobienstwo slabo wygladajacego ramienia po 200 aktualizacjach = 0,0000;
# przy eta = 0,10 i K = 9 podloga eta/K = 0,0111, obserwowane 0,0112. Koszt w replayie:
# -0,003 na rekordzie i -1,7% zebranej poprawy (docs/czytaj/08_teoria.md §12-§13).
ETA = 0.10


class ThompsonController(StrategyController):

    name = "thompson"
    contextual = False

    def __init__(self, seed: int | None = None, coverage: bool = False,
                 reward_scale: str = "signed", eta: float = ETA, bernoulli: bool = False):
        super().__init__(seed)
        # bernoulli=True: nagroda r w [0,1] zamieniana na probe Bernoulliego(r) przed
        # aktualizacja. Tak dzialaja analizy Agrawala-Goyala, ktore cytujemy - ich posterior
        # Beta zaklada obserwacje 0/1. Aktualizacja ulamkowa (domyslna) ma ta sama srednia
        # przyrostu, ale nie jest objeta cytowanym twierdzeniem (docs/czytaj/15, zadanie 0.4).
        self.bernoulli = bool(bernoulli)
        # "signed": nagroda w [-1,1], mapowana przez (r+1)/2. "unit": nagroda juz w [0,1]
        # (paired_ei), mapowanie bylo by bledem - patrz reward.REWARD_SCALE.
        self.reward_scale = reward_scale
        # coverage=True wymusza po jednym pociagnieciu kazdej akcji. Domyslnie WYLACZONE:
        # ma deterministyczny koszt Sigma(mu*-mu_a) = 3,94 jednostki nagrody przy maksymalnym
        # osiagalnym zysku 3,24 (T=10), a w replayie na zalogowanych nagrodach jest
        # nierozroznialne od czystego TS na kryterium max (0,613 vs 0,608). Wlasciwa odpowiedzia
        # na T ~ K jest wiekszy budzet, nie wymuszona eksploracja - docs/czytaj/08_teoria.md §9.
        self.coverage = coverage
        self.eta = float(eta)
        k = len(self.strategies)
        self.alpha = np.ones(k)
        self.beta = np.ones(k)
        # Osobny posterior ZGODNOSCI WYKONANIA (epsilon_a z docs/czytaj/08_teoria.md §3). Gdy kontrakt
        # nie zostal spelniony, o jakosci akcji nie dowiedzielismy sie NICZEGO - dowiedzielismy
        # sie o wykonawcy. Mieszanie tych dwoch rzeczy karalo najlepsza akcje za cudza porazke:
        # na przebiegu 20260926_200345 'ensemble' dostalo 7 x beta+=1 za iteracje, w ktorych
        # generator odtworzyl ten sam zespol, wiec srednia posteriora spadla z ~0,87 do ~0,25.
        # Wybor uzywa iloczynu theta~ * eps~, czyli wartosci efektywnej mu~_a z Lematu 3.1.
        self.eps_alpha = np.ones(k)
        self.eps_beta = np.ones(k)

    def select(self, context=None, allowed=None) -> str:
        idx = [i for i, s in enumerate(self.strategies) if allowed is None or s in allowed]
        if not idx:
            idx = list(range(len(self.strategies)))
        # Pokrycie: akcja bez zadnej obserwacji (ani w przebiegu, ani w priorze - alpha+beta
        # rowne 2) dostaje jedna gwarantowana probe, zanim posterior zacznie ja omijac.
        # Zmierzone: przy K=9, T=8 i Beta(1,1) decision_rule nie wylosowano w 24 losowaniach
        # (P(pominiecia) = (8/9)^8 ~ 39%). Faza inicjalizacji "kazde ramie raz" jest
        # standardowa w analizach zalu i dodaje staly skladnik +K.
        untried = [i for i in idx if abs(self.alpha[i] + self.beta[i] - 2.0) < 1e-9]
        if untried and self.coverage:
            return self.strategies[untried[int(self.rng.randint(len(untried)))]]
        # Podloga eksploracji: z prawdopodobienstwem eta wybor jednostajny z A(D).
        # Daje P(u_t = k* | H_t) >= eta / |A(D)| w KAZDEJ chwili. Czysty TS tego nie
        # spelnia - jego celem jest P -> 0 dla ramion, ktore wygladaja slabo - a bez tej
        # podlogi krok 4 dowodu zbieznosci nie przechodzi (patrz docs/czytaj/08_teoria.md §12).
        # Koszt zmierzony w replayu: eta = 0,10 to -0,003 na rekordzie i -1,7% zebranej
        # poprawy. Faza pokrycia "kazda akcja raz" NIE zastepuje tej podlogi: placi caly
        # koszt eksploracji z gory i po przejsciu nie daje zadnej gwarancji na krok.
        if self.eta > 0 and self.rng.rand() < self.eta:
            return self.strategies[idx[int(self.rng.randint(len(idx)))]]
        # Thompson na wartosci EFEKTYWNEJ: jakosc akcji razy prawdopodobienstwo, ze wykonawca
        # ja zrealizuje. Akcja swietna, ale niewykonalna przez generatora, przestaje wygrywac
        # losowania - i to bez zadnej staloj z reki, bo oba czynniki sa uczone z danych.
        samples = [self.rng.beta(self.alpha[i], self.beta[i])
                   * self.rng.beta(self.eps_alpha[i], self.eps_beta[i]) for i in idx]
        return self.strategies[idx[int(np.argmax(samples))]]

    def update(self, strategy: str, reward: float, context=None) -> None:
        if strategy not in self.strategies:
            return
        i = self.strategies.index(strategy)
        normalized = reward if self.reward_scale == "unit" else (reward + 1) / 2
        normalized = float(np.clip(normalized, 0.0, 1.0))
        if self.bernoulli:
            normalized = float(self.rng.rand() < normalized)
        self.alpha[i] += normalized
        self.beta[i] += (1 - normalized)

    def update_compliance(self, strategy: str, ok: bool) -> None:
        """Uczy posterior zgodnosci wykonania. ok=False nie dotyka posteriora jakosci."""
        if strategy not in self.strategies:
            return
        i = self.strategies.index(strategy)
        if ok:
            self.eps_alpha[i] += 1.0
        else:
            self.eps_beta[i] += 1.0

    def to_dict(self) -> dict:
        return {"controller": self.name, "bernoulli": self.bernoulli,
                "alpha": self.alpha.tolist(), "beta": self.beta.tolist(),
                "eps_alpha": self.eps_alpha.tolist(), "eps_beta": self.eps_beta.tolist()}

    def apply_prior(self, prior: dict) -> None:
        """prior: {akcja: [alpha, beta]} - z analysis/priors_from_log.py. Nadpisuje Beta(1,1)
        tylko dla akcji obecnych w priorze; reszta zostaje nieinformacyjna."""
        for i, s in enumerate(self.strategies):
            if s in (prior or {}):
                a, b = prior[s]
                self.alpha[i], self.beta[i] = float(a), float(b)

    def from_dict(self, d: dict) -> None:
        # stan zapisany przy innej liczbie akcji (np. sprzed dodania derived_features /
        # decision_rule): przenosimy wspolny prefiks, nowe akcje zostaja z priorem
        for key in ("alpha", "beta", "eps_alpha", "eps_beta"):
            if key in d:
                saved = np.array(d[key], dtype=float)
                cur = getattr(self, key)
                n = min(len(saved), len(cur))
                cur[:n] = saved[:n]

    def snapshot(self) -> dict:
        return {
            "posterior_mean": {s: float(self.alpha[i] / (self.alpha[i] + self.beta[i]))
                               for i, s in enumerate(self.strategies)},
        }
