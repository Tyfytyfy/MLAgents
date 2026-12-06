"""Wymuszanie wykonania zamówionej akcji detektorem AST (ramię ENF, par_automation/protokol_v2.md §6).

Pętla wewnętrzna: wartość zadana = akcja `a` ze sterownika, pomiar = zbiór wykonanych akcji `D` z detektora
(`mlagents/control/action_detector.py`, wersja zamrożona c909599), regulator = odrzucenie kodu z informacją zwrotną.

Warunek przyjęcia (protokół §3.1, „czysto, wąsko”): a ∈ D oraz D ∖ A(a) ⊆ {a}. `D = None` (kod nieparsowalny):
bez odrzucenia. Oba kody (lider i kandydat) muszą być w tej samej postaci: po podmianie protokołu ewaluacji.
"""
from mlagents.control.action_detector import detect_actions

# Dozwolone skutki uboczne (protokół §3.1). Przy zmianie algorytmu detektor przypisuje balansowaniu argumenty wag
# klas modelu (BALANCING_KWARGS), które nowa rodzina modelu przepisuje; dopuszczamy każdą zmianę balansowania.
ALLOWED_SIDE_EFFECTS = {"ALGORITHM_SELECTION": frozenset({"class_balancing"})}

ENF_LOG = "enf_log.jsonl"


def enf_check(requested: str, leader_code: str | None, new_code: str) -> tuple[bool | None, list | None, str]:
    """(przyjęty, D, powód). przyjęty=None: brak rozstrzygnięcia (brak lidera albo kod nieparsowalny)."""
    if not requested or not leader_code:
        return None, None, ""
    d = detect_actions(leader_code, new_code)
    if d is None:
        return None, None, ""
    extra = sorted(d - {requested} - ALLOWED_SIDE_EFFECTS.get(requested, frozenset()))
    if requested not in d:
        return False, sorted(d), (f"zamówiona akcja '{requested}' NIE została wykonana; w kodzie zmieniło się: "
                                  f"{sorted(d) or 'nic'}. Zrealizuj '{requested}' i nie zmieniaj niczego innego.")
    if extra:
        return False, sorted(d), (f"akcja '{requested}' wykonana, ale zmieniono TAKŻE: {extra}. W tej rundzie wolno "
                                  f"zmienić wyłącznie '{requested}'; cofnij pozostałe zmiany do wersji lidera.")
    return True, sorted(d), ""


def is_clean_narrow(requested: str, d) -> bool | None:
    if d is None:
        return None
    d = set(d)
    return requested in d and not (d - {requested} - ALLOWED_SIDE_EFFECTS.get(requested, frozenset()))
