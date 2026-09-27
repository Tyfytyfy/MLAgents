"""Czy cel uzytkownika jest w ogole osiagalny na tym zbiorze.

Zalozenie 2 twierdzenia o zbieznosci (docs/czytaj/08_teoria.md §12) mowi, ze dopoki cel nie jest
osiagniety, istnieje akcja poprawiajaca wynik. To zalozenie POSTULUJE osiagalnosc celu:
jesli uzytkownik zada 99% na zbiorze, ktorego sufit jest okolo 88%, jest ono falszywe,
a petla przepala caly budzet na cel, ktorego nie da sie dosiegnac.

Zmierzone (docs/czytaj/08_teoria.md §13): prawdopodobienstwo p, ze najlepsza akcja poprawi rekord,
jest niemal liniowa funkcja zapasu do sufitu - korelacja Pearsona 0,975 na czterech zbiorach
(cmc 0,009 -> p 0,255; vehicle 0,091 -> p 0,714). Zapas nie jest wiec ciekawostka
organizacyjna, tylko wielkoscia, od ktorej zalezy sama teza.

Sufit szacujemy z przesiewu: results/screen_cc18_v1.csv, kolumna `tabpfn` (TabPFN jako
przyrzad do mierzenia sufitu), z odwrotem do `probe_best`, gdy TabPFN nie byl liczony.
Oszacowanie jest niepewne, dlatego domyslnie tylko RAPORTUJEMY. Przyciecie celu wlacza
flaga --cap-target: ciche obnizanie celu uzytkownika jest zla domyslna decyzja.
"""

import csv
from pathlib import Path

SCREEN = Path("results/screen_cc18_v1.csv")
# Ponad sufit sondy i TabPFN-a nasz system czasem wychodzi (na balance-scale doszedl do 1,000
# przy sufiecie 0,987), wiec do oszacowania dokladamy marginesd. Bez niego przyciecie celu
# odbieraloby systemowi wyniki, ktore faktycznie osiagal.
MARGIN = 0.03


def ceiling(dataset: str) -> tuple[float | None, str]:
    """(oszacowanie sufitu, zrodlo). None, gdy zbioru nie ma w przesiewie."""
    if not SCREEN.exists():
        return None, "brak pliku przesiewu"
    try:
        for row in csv.DictReader(open(SCREEN, encoding="utf-8")):
            if row.get("dataset") != dataset:
                continue
            for kol, zrodlo in (("tabpfn", "TabPFN"), ("probe_best", "sonda")):
                try:
                    v = float(row.get(kol, ""))
                except (TypeError, ValueError):
                    continue
                if v == v:                      # nie NaN
                    return v, zrodlo
            return None, "wiersz bez wartosci"
    except OSError:
        return None, "blad odczytu przesiewu"
    return None, "zbioru nie ma w przesiewie"


def check_target(target: float | None, dataset: str | None,
                 cap: bool = False) -> tuple[float | None, str]:
    """Zwraca (cel po ewentualnym przycieciu, komunikat diagnostyczny)."""
    if target is None or not dataset:
        return target, ""
    sufit, zrodlo = ceiling(dataset)
    if sufit is None:
        return target, f"OSIAGALNOSC: sufitu nie znam ({zrodlo}) - cel {target:.3f} bez oceny"
    gorny = sufit + MARGIN
    zapas = gorny - target
    if target <= gorny:
        return target, (f"OSIAGALNOSC: cel {target:.3f} <= sufit {sufit:.3f} ({zrodlo}) "
                        f"+ margines {MARGIN:.2f} = {gorny:.3f}; zapas {zapas:+.3f}")
    kom = (f"OSIAGALNOSC: cel {target:.3f} PRZEKRACZA sufit {sufit:.3f} ({zrodlo}) "
           f"+ margines {MARGIN:.2f} = {gorny:.3f} o {-zapas:.3f}. Zalozenie 2 twierdzenia "
           f"o zbieznosci jest tu falszywe (docs/czytaj/08_teoria.md §12)")
    if cap:
        return gorny, kom + f" - przycinam cel do {gorny:.3f} (--cap-target)"
    return target, kom + " - nie przycinam; wlacz --cap-target, zeby przyciac"
