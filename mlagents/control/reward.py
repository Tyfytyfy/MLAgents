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


PAIRED_TAU = 3.0           # skala statystyki t: |t| >= tau nasyca nagrode


def paired_reward(current: float, best_before: float, previous: float,
                  metric_direction: str = "maximize", times_used: int = 0,
                  history: list | None = None, current_folds: list | None = None,
                  best_folds: list | None = None) -> tuple[float, dict]:
    """Przyrost wobec lidera liczony PER FOLD, na tych samych foldach (docs/czytaj/08_teoria.md §2).

    Zmierzone: headroom za +0,005 daje 0,026 -> po mapowaniu na [0,1] 0,513, a za brak
    zmiany 0,500 - Thompson nie odroznia poprawy od powtorki. Roznice sparowane maja
    wariancje 2 sigma^2 (1 - rho)/n zamiast 2 sigma^2/n (rho = 0,61-0,71 -> 2-3x mniej),
    a statystyka t rozciaga wynik na cala skale: +0,005 -> ok. +0,3, powtorka -> 0,
    -0,03 -> -1.

    Gdy wektorow foldow brak (stare wpisy, inne protokoly), spada do tanh_reward.
    """
    if not current_folds or not best_folds or len(current_folds) != len(best_folds):
        r, d = tanh_reward(current, best_before, previous, metric_direction, times_used, history)
        d["wariant"] = "paired->tanh (brak foldow)"
        return r, d
    diffs = np.asarray(current_folds, float) - np.asarray(best_folds, float)
    if metric_direction == "minimize":
        diffs = -diffs
    n = len(diffs)
    mean, sd = float(diffs.mean()), float(diffs.std(ddof=1)) if n > 1 else 0.0
    se = max(sd / math.sqrt(n), MIN_SIGMA / math.sqrt(n))
    t = mean / se
    reward = max(-1.0, min(1.0, t / PAIRED_TAU))
    return reward, {"wariant": "paired", "delta": mean, "sd_paired": sd, "t": t, "n": n}


def paired_ei_reward(current: float, best_before: float, previous: float,
                     metric_direction: str = "maximize", times_used: int = 0,
                     history: list | None = None, current_folds: list | None = None,
                     best_folds: list | None = None) -> tuple[float, dict]:
    """Nagroda sparowana OBCIETA OD DOLU: r+ = max(r, 0). Skala [0,1] (patrz REWARD_SCALE).

    Uzasadnienie 1 - dynamika petli. Lider jest nietykalny: current_best_solution podmienia
    sie tylko przy ostrej poprawie, a wszystkie galezie generatora buduja od niego, nie od
    ostatniego kodu. Sprawdzone na 148 przebiegach: 0 spadkow rekordu na 1527 przejsciach,
    a po wyraznie gorszej iteracji nastepna jest lepsza o +0,026 (wraca w gore w 68%).
    Czyli nieudana iteracja kosztuje DOKLADNIE jedna iteracje - tyle samo dla kazdej akcji,
    i jest to juz uwzglednione przez sam fakt pociagniecia. Karanie ponad to liczy podwojnie
    koszt, ktory nie istnieje: dla V_T = max_t value_t pochodna po pogorszeniu wynosi zero.

    Uzasadnienie 2 - wielkosc, ktora estymujemy. E[r+] = P(r>0) * E[r | r>0], czyli
    prawdopodobienstwo poprawy razy jej wielkosc = Expected Improvement (Jones, Schonlau,
    Welch 1998). Posterior Beta zbiega wiec do tego, co petla naprawde maksymalizuje.

    Uzasadnienie 3 - literatura. Adaptive Operator Selection nagradza operator najlepsza
    poprawa, nie srednia (Fialho, Da Costa, Schoenauer, Sebag: PPSN 2008, LION 2009);
    MAB ekstremalny bije MAB na sredniej. Nasze akcje sa operatorami mutacji.

    Pomiar na 826 zalogowanych nagrodach: korelacja rangowa E[r] vs E[r+] = 0,23, czyli
    przestawia cala przestrzen (HYPERPARAMETERS 6->2, ALGORITHM_SELECTION 7->4,
    encoding_method 2->9). Obecny sterownik rozdziela budzet niemal odwrotnie do wartosci:
    'ensemble' ma E[r+] = 0,453 i 5,0% pociagniec, 'ALGORITHM_SELECTION' 0,140 i 22,5%.
    Obciecie ZMNIEJSZA wariancje (sd 0,568 -> 0,381 dla 'ensemble'), wiec uczy sie latwiej:
    luka lider-drugi 0,261 przy sd 0,224 to ~4,7 pociagniecia na rozroznienie.

    Cena: tracimy informacje, JAK zle akcja zawiodla (feature_selection ma E[r] = -0,517).
    Jest nieistotna dla V_T dopoki lider jest nietykalny - stad uzasadnienie 1.
    """
    r, d = paired_reward(current, best_before, previous, metric_direction, times_used,
                         history, current_folds, best_folds)
    d["r_raw"] = r
    d["wariant"] = "paired_ei" if d.get("wariant") == "paired" else f"{d.get('wariant')}->ei"
    return max(r, 0.0), d


REWARDS = {
    "legacy": legacy_reward,
    "headroom": headroom_reward,
    "tanh": tanh_reward,
    "paired": paired_reward,
    "paired_ei": paired_ei_reward,
}

# Skala, w ktorej dana funkcja zwraca nagrode. Kontroler musi wiedziec, czy mapowac
# [-1,1] -> [0,1], czy wartosc jest juz jednostkowa. Bez tego r+ zostalby przesuniety
# do [0,5; 1] i posterior estymowalby (1 + E[r+])/2 zamiast E[r+].
REWARD_SCALE = {
    "legacy": "signed", "headroom": "signed", "tanh": "signed", "paired": "signed",
    "paired_ei": "unit",
}


def reward_scale(name: str | None) -> str:
    return REWARD_SCALE.get(name or DEFAULT_REWARD, "signed")

DEFAULT_REWARD = "headroom"


def get_reward_fn(name: str | None):
    name = name or DEFAULT_REWARD
    if name not in REWARDS:
        raise ValueError(f"Nieznana funkcja nagrody '{name}'. Dostępne: {sorted(REWARDS)}")
    return REWARDS[name]
