"""Log zgodnosci wykonania - zadanie 0.1 z docs/czytaj/15_program_eksperymentow.md (Z0).

Jeden wiersz compliance_log.jsonl na kazde wywolanie wykonawcy kodu z zamowiona akcja:
co zamowiono, co zmienilo sie wobec lidera, czy to zgodne, czy nie zmienilo sie nic,
czy plik jest identyczny z poprzednim, temperatura generatora i tryb maski. Dotad epsilon
odtwarzalismy po fakcie z plikow kodu (analysis/compliance.py), a pole executed_strategy
tylko powtarzalo zamowienie.

Iteracja moze miec kilka rewizji (debugowanie, duplikat, powtorka kontraktu); o zgodnosci
iteracji decyduje OSTATNIA rewizja - tak samo jak w analysis/compliance.py (last_code).
"""

import json
import os
from collections import defaultdict
from pathlib import Path

from mlagents.control.strategy_contract import executed_actions
from mlagents.llm import generation_params, temperature_applied

LOG_NAME = "compliance_log.jsonl"


def compliance_record(iteration: int, revision: int, requested: str | None, leader_code: str | None,
                      new_code: str, previous_code: str | None, *, duplicate: bool,
                      temperature: float, mask_mode: str,
                      temperature_applied: bool = True) -> dict:
    """Rekord zgodnosci jednej generacji. Bez lidera zgodnosc jest nieznana (None)."""
    if leader_code:
        wykonane = sorted(executed_actions(leader_code, new_code))
        zgodna = (requested in wykonane) if requested else None
        nic = not wykonane
    else:
        wykonane = zgodna = nic = None
    return {
        "iteration": iteration,
        "revision": revision,
        "requested": requested,
        "baseline": "leader",
        "executed": wykonane,
        "compliant": zgodna,
        "nothing_changed": nic,
        "identical_to_previous": (None if previous_code is None
                                  else new_code.strip() == previous_code.strip()),
        "duplicate": bool(duplicate),
        "temperature": float(temperature),
        # False: dostawca nie przyjmuje temperatury (Claude 5.x), dekodowanie domyslne modelu
        "temperature_applied": bool(temperature_applied),
        "mask_mode": mask_mode,
    }


def run_log_dir(state: dict) -> str | None:
    """Katalog przebiegu dla zbioru - ten sam, w ktorym leza code_*.py i strategy_log.jsonl."""
    base_dir = state.get("solutions_base_dir")
    if not base_dir:
        return None
    name = state.get("dataset_name") or os.path.basename(
        state.get("data_file_path", "unknown")).replace(".csv", "")
    return os.path.join(base_dir, name)


def append_jsonl(path: str | Path, record: dict) -> None:
    try:
        os.makedirs(os.path.dirname(str(path)) or ".", exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception as e:
        print(f"Nie udało się zapisać {path}: {e}")


def append_run_log(state: dict, filename: str, record: dict) -> None:
    out_dir = run_log_dir(state)
    if out_dir:
        append_jsonl(os.path.join(out_dir, filename), record)


def compliance_from_log(path: str | Path) -> dict:
    """Zgodnosc przebiegu z logu: ostatnia rewizja kazdej iteracji o znanej zgodnosci."""
    ostatnia = {}
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if r["compliant"] is None:
            continue
        if r["iteration"] not in ostatnia or r["revision"] >= ostatnia[r["iteration"]]["revision"]:
            ostatnia[r["iteration"]] = r
    per_arm = defaultdict(lambda: [0, 0])
    for r in ostatnia.values():
        per_arm[r["requested"]][0] += int(r["compliant"])
        per_arm[r["requested"]][1] += 1
    return {"ok": sum(v[0] for v in per_arm.values()),
            "total": sum(v[1] for v in per_arm.values()),
            "per_arm": dict(per_arm)}


def saved_code(sol_dir: str | Path, iteration: int, max_revision: int | None = None) -> str | None:
    """Ostatnia zapisana rewizja kodu iteracji (code_{it}_{rev}.py), opcjonalnie <= max_revision."""
    revs = []
    for p in Path(sol_dir).glob(f"code_{iteration}_*.py"):
        try:
            rev = int(p.stem.rsplit("_", 1)[-1])
        except ValueError:
            continue
        if max_revision is None or rev <= max_revision:
            revs.append((rev, p))
    return max(revs)[1].read_text(encoding="utf-8") if revs else None


def log_generation(state: dict, sol_dir: str, iteration: int, revision: int, new_code: str,
                   duplicate: bool, leader_id: str = "", fingerprint: str = "") -> None:
    """Dopisuje rekord zgodnosci dla zapisanej generacji.

    Lider i poprzednik sa czytani z ZAPISANYCH plikow, bo zapis jest juz po narzuceniu
    protokolu ewaluacji - tak samo jak w analysis/compliance.py. Kod lidera ze stanu jest
    sprzed narzucenia i porownanie z nim widzialoby zmiany w sekcjach kanonicznych.
    """
    requested = state.get("change_focus")
    if not requested:
        return
    best_it = (state.get("current_best_solution") or {}).get("iteration")
    leader = saved_code(sol_dir, best_it) if best_it is not None else None
    previous = (saved_code(sol_dir, iteration, revision - 1) if revision > 0
                else saved_code(sol_dir, iteration - 1))
    temperature, seed = generation_params(state)
    rekord = compliance_record(
        iteration, revision, requested, leader, new_code, previous, duplicate=duplicate,
        temperature=temperature, mask_mode=state.get("mask_mode") or "full",
        temperature_applied=temperature_applied("code_generator_agent"))
    # Para (lider, akcja) i odcisk wyniku: bez nich p z Tw.2 trzeba odtwarzac z plikow kodu,
    # a stan pochlaniajacy (ten sam lider + ta sama akcja -> ten sam kod) nie jest widoczny.
    rekord.update(seed=seed, leader_iteration=best_it, leader_id=leader_id or "", fingerprint=fingerprint or "")
    append_jsonl(os.path.join(sol_dir, LOG_NAME), rekord)
