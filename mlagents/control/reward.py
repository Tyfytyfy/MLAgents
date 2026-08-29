"""Funkcje nagrody dla pętli poprawy — wymienne przez state["reward_fn"].

Dostępne warianty:

    "legacy"    — funkcja z pracy mgr: sigmoida ze zmiany względnej + premie + kary.
                  Zachowana dla odtwarzalności starych wyników. NIE ZALECANA:
                  pomiar na 251 zapisanych iteracjach wykazał, że wybór strategii
                  tłumaczy w niej tyle wariancji, co losowe przetasowanie etykiet
                  (eta^2 = 0.066 przy poziomie losowym 0.061, iloraz 1.09).
                  Innymi słowy nie niesie informacji o tym, którą strategię wybrano.

    "headroom"  — domknięcie pozostałego zapasu (domyślna):

                      r = (wynik - rekord_przed) / (sufit - rekord_przed)

                  Mierzy, jaką część tego, co zostało do zdobycia, domknęła ta iteracja.
                  Ten sam przyrost jest wart więcej przy wysokim rekordzie, bo tam jest
                  trudniejszy. Bez premii, kar i dobieranych stałych.

                  UWAGA: wcześniej podawany iloraz 6.62 pochodził z przebiegów
                  zawierających wyciek danych i trzy różne protokoły walidacji naraz.
                  Przeliczone na czystym przebiegu (20260829_001705, 98 nagród, jeden
                  protokół): eta^2 = 0.267, iloraz 2.16. Wada strukturalna: mianownikiem
                  jest zapas nad rekordem, więc przy rekordzie 0.80 poprawa o 1 pp daje
                  +0.05, a spadek do 0.39 daje -2.05 przycięte do -1.0. Kary saturują się,
                  nagrody nie sięgają +0.2 — zmierzony zakres [-1.000, +0.155].

    "tanh"      — przyrost w skali rozrzutu wyników przebiegu, z płynnym nasyceniem:

                      r = tanh((wynik - rekord_przed) / sigma)

                  sigma to odchylenie standardowe wyników dotychczasowych w tym przebiegu,
                  więc skala dobiera się sama do zbioru. Ta sama skala dla zysków i strat
                  usuwa asymetrię headroom. Na czystym przebiegu: eta^2 = 0.359,
                  iloraz 2.78 — najlepszy z sześciu porównanych wariantów, zakres
                  [-1.00, +0.96].

Analiza porównawcza wariantów: analysis/reward_variants.py
"""

import math

import numpy as np

CEILING = 1.0


def legacy_reward(current: float, best_before: float, previous: float,
                  metric_direction: str = "maximize", times_used: int = 0,
                  history: list | None = None) -> tuple[float, dict]:
    """Wersja z pracy mgr. Zachowana wyłącznie dla odtwarzalności."""
    delta = current - best_before
    if metric_direction == "minimize":
        delta = -delta
    relative_change = (delta / best_before * 100) if best_before else delta * 100

    base = (2 / (1 + math.exp(-0.3 * relative_change))) - 1
    bonus = penalty = 0.0
    if delta > 0:
        bonus += 0.3
    if relative_change > 15:
        bonus += 0.2
    if abs(relative_change) < 0.5:
        penalty += 0.25
    if times_used > 2 and delta <= 0:
        penalty += 0.15 * (times_used - 2)

    reward = max(-1.0, min(1.0, base + bonus - penalty))
    return reward, {
        "wariant": "legacy", "delta": delta, "relative_change_pct": relative_change,
        "base": base, "bonus": bonus, "penalty": penalty,
    }


def headroom_reward(current: float, best_before: float, previous: float,
                    metric_direction: str = "maximize", times_used: int = 0,
                    history: list | None = None) -> tuple[float, dict]:
    """Jaka część pozostałego zapasu została domknięta.

    Przy maksymalizacji sufitem jest 1.0. Przy minimalizacji rolę zapasu pełni sam
    rekord (dążymy do zera), więc r = (rekord - wynik) / rekord.
    """
    if metric_direction == "minimize":
        zapas = max(best_before, 1e-6)
        raw = (best_before - current) / zapas
    else:
        zapas = max(CEILING - best_before, 1e-6)
        raw = (current - best_before) / zapas

    reward = max(-1.0, min(1.0, raw))
    return reward, {
        "wariant": "headroom", "delta": current - best_before,
        "zapas": zapas, "raw": raw,
    }


MIN_SIGMA = 0.005          # podłoga skali: bez niej pierwsze iteracje saturują nagrodę


def tanh_reward(current: float, best_before: float, previous: float,
                metric_direction: str = "maximize", times_used: int = 0,
                history: list | None = None) -> tuple[float, dict]:
    """Przyrost w skali rozrzutu wyników przebiegu, z płynnym nasyceniem.

    Motywacja: headroom dzieli przez zapas nad rekordem, więc pogorszenia saturują się
    na -1, a poprawy nie sięgają +0.2. Tutaj mianownik jest ten sam dla obu kierunków,
    a tanh zachowuje uporządkowanie wartości skrajnych zamiast je obcinać.

    sigma liczone NARASTAJĄCO — z wyników znanych w momencie decyzji, nie z całego
    przebiegu. Na starcie, gdy historia jest krótka, obowiązuje MIN_SIGMA.
    """
    delta = current - best_before
    if metric_direction == "minimize":
        delta = -delta

    values = [v for v in (history or []) if isinstance(v, (int, float))]
    sigma = float(np.std(values)) if len(values) >= 2 else 0.0
    sigma = max(sigma, MIN_SIGMA)

    reward = float(math.tanh(delta / sigma))
    return reward, {
        "wariant": "tanh", "delta": delta, "sigma": sigma,
        "n_history": len(values), "raw": delta / sigma,
    }


REWARDS = {
    "legacy": legacy_reward,
    "headroom": headroom_reward,
    "tanh": tanh_reward,
}

DEFAULT_REWARD = "headroom"


def get_reward_fn(name: str | None):
    name = name or DEFAULT_REWARD
    if name not in REWARDS:
        raise ValueError(f"Nieznana funkcja nagrody '{name}'. Dostępne: {sorted(REWARDS)}")
    return REWARDS[name]
