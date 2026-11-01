"""Zamrozone stany do powtorek (zadanie 0.5, badania Z3 i K1a).

Przebieg z `--snapshot-states` zapisuje stan na wejsciu generatora przy PIERWSZEJ generacji
kazdej iteracji: sterownik juz wybral akcje, a wykonawca jeszcze nic nie zrobil. Z takiego
stanu `experiments/replay_state.py` sklada wiele niezaleznych zamowien dowolnej akcji wobec
tego samego lidera i tej samej historii - to jest stan s z (Z2) i (Z3) w Tw.2.

Pickle zamiast JSON-a, bo stan niesie wiadomosci LangChain i obiekty timedelta; odczyt tylko
z wlasnych przebiegow.
"""

import gzip
import os
import pickle

SNAPSHOT_DIR = "state_snapshots"


def _execution_in_iteration(state: dict) -> bool:
    it = state.get("iteration_count", 0)
    for m in state.get("messages") or []:
        d = m.additional_kwargs if hasattr(m, "additional_kwargs") else (m if isinstance(m, dict) else {})
        if d.get("type") == "code_execution" and d.get("iteration", it) == it:
            return True
    return False


def snapshot_path(sol_dir: str, iteration: int) -> str:
    return os.path.join(sol_dir, SNAPSHOT_DIR, f"state_{iteration}.pkl.gz")


def maybe_snapshot(state: dict, sol_dir: str | None) -> str | None:
    """Zapisuje stan, jesli flaga jest wlaczona i to pierwsza generacja iteracji >= 1.

    Iteracja 0 to kod startowy bez akcji sterownika - nie ma czego powtarzac.
    """
    if not (state.get("snapshot_states") and sol_dir and state.get("change_focus")):
        return None
    if state.get("iteration_count", 0) < 1 or _execution_in_iteration(state):
        return None
    path = snapshot_path(sol_dir, state["iteration_count"])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with gzip.open(path, "wb") as f:
        pickle.dump(dict(state), f)
    return path


def load_snapshot(path: str) -> dict:
    with gzip.open(path, "rb") as f:
        return pickle.load(f)
