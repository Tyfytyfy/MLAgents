"""Dane do strony „Gwarancja a praktyka”: zmierzone parametry stanów Z3 i czasy z Z4.

Dla każdego stanu Z3 (pilotaż i potwierdzenie): lider, cel y* = b + 2Δ, m, maska akcji w stanie (Z1 wymaga,
by akcja poprawiająca była w A(D_t); akcji zablokowanej podłoga nie wylosuje), dla akcji etapu 2
liczba sukcesów (definicja z kroku 2 dowodu Tw. 2: wynik >= min(lider + Δ, y*)), dolne granice
Cloppera-Pearsona p i ε z poprawką Bonferroniego, oraz czas dojścia do celu w przebiegu Z4,
z którego stan pochodzi (ucięty w horyzoncie). Do tego krzywe Kaplana-Meiera z analizy Z4.

Uruchamiane w katalogu results/controller_study:
    python -m analysis.bounds_data --out-states states.json --out-survival survival.json
"""

import argparse
import csv
import glob
import json
import math
import os
import re
from pathlib import Path

from scipy.stats import beta

DELTA = 0.005
ROOT_PREFIX = "../.."   # ścieżki stanów w replay.jsonl są względem katalogu repozytorium
HORIZON = 25
PHASES = [("potwierdzenie", "z3c", 18), ("pilotaz", "z3", 20)]   # (faza, katalog, komórki Bonferroniego)


def lower_bound(k: int, n: int, cells: int, alpha: float = 0.05) -> float:
    return 0.0 if k == 0 else float(beta.ppf(alpha / cells, k, n - k + 1))


def blocked_actions(snapshot_path: str) -> list[str]:
    """Akcje, których maska sterownika w tym stanie nie dopuszcza (tak jak w przebiegu Z4)."""
    from mlagents.agents.improvement_agent import _policz_kolumny_tekstowe
    from mlagents.control.base import STRATEGIES
    from mlagents.control.state_snapshot import load_snapshot
    from mlagents.control.strategy_contract import available_strategies
    from mlagents.utils.extract_text import get_generated_code_from_messages
    st = load_snapshot(snapshot_path)
    meta = st.get("dataset_meta") or {}
    code = (get_generated_code_from_messages(st.get("messages") or []) or {}).get("generated_code", "") or ""
    n_text = meta.get("n_text_columns")
    if n_text is None:
        n_text = _policz_kolumny_tekstowe(st)
    _, blocked = available_strategies(STRATEGIES, meta, code, n_text, trial_log=st.get("trial_log"),
                                      mask=st.get("mask_mode") or "full")
    return sorted(blocked)


def leader_after(dataset: str, seed: int) -> dict[int, float | None]:
    """Lider po każdej iteracji przebiegu Z4 (ramię η = 0,1)."""
    log = glob.glob(f"z4/eta0.1/{dataset}/seed{seed}/solutions/*/*/trial_log.jsonl")[0]
    best, out = None, {}
    for line in open(log, encoding="utf-8"):
        t = json.loads(line)
        if t.get("status") == "success" and t.get("accuracy") is not None:
            best = t["accuracy"] if best is None else max(best, t["accuracy"])
        out[t["iteration"]] = best
    return out


def state_rows() -> list[dict]:
    probe = {(r["dataset"], int(r["split_seed"])): float(r["selection_score"])
             for r in csv.DictReader(open("z4_probe.csv", encoding="utf-8"))}
    rows = []
    for phase, root, cells in PHASES:
        for f in sorted(glob.glob(f"{root}/*/replay.jsonl")):
            m = re.match(r"(.+)_s(\d+)_state(\d+)", Path(f).parent.name)
            dataset, seed, state = m.group(1), int(m.group(2)), int(m.group(3))
            replays = [json.loads(line) for line in open(f, encoding="utf-8")]
            target = probe[(dataset, seed)] + 2 * DELTA
            leader = replays[0]["leader_accuracy"]
            need = min(leader + DELTA, target)
            path = leader_after(dataset, seed)
            tau = next((t - state + 1 for t in range(state, HORIZON)
                        if path.get(t) is not None and path[t] >= target), None)
            stage2 = [r for r in replays if r.get("stage") == 2]
            blocked = blocked_actions(os.path.join(ROOT_PREFIX, replays[0]["snapshot"]))
            for action in sorted({r["action"] for r in stage2}):
                rr = [r for r in stage2 if r["action"] == action]
                hits = sum(bool(r["executed"] and r.get("accuracy") is not None and r["accuracy"] >= need)
                           for r in rr)
                comp = sum(bool(r["compliant"]) for r in rr)
                rows.append({
                    "phase": phase, "dataset": dataset, "seed": seed, "state": state,
                    "state_key": f"{phase}|{dataset}|{seed}|{state}",
                    "leader": leader, "target": target,
                    "before_target": leader < target,
                    "m": max(1, math.ceil((target - leader) / DELTA - 1e-9)) if leader < target else 0,
                    "action": action, "allowed": action not in blocked, "n": len(rr), "hits": hits,
                    "p_lb": lower_bound(hits, len(rr), cells),
                    "eps_lb": lower_bound(comp, len(rr), cells),
                    "complete": len(replays) >= 380,
                    "tau_observed": tau, "horizon_left": HORIZON - state,
                })
    return rows


def survival_rows(analysis_path: str = "z4_analysis.json") -> list[dict]:
    h1 = json.load(open(analysis_path, encoding="utf-8"))["H1"]
    rows = []
    for key, v in h1.items():
        dataset, eta = key.split("|eta=")
        for target in ("m1", "m2", "m4"):
            for t, s in enumerate(v[target]["survival"], start=1):
                rows.append({"dataset": dataset, "eta": eta, "target": target, "t": t,
                             "survival": s, "runs": v["n"], "reached": v[target]["reached"]})
    return rows


def _with_code(rows: list[dict], note: str) -> dict:
    code = Path(__file__).read_text(encoding="utf-8")
    return {"rows": rows, "meta": [{"label": "bounds_data.py", "value": code, "type": "code",
                                    "lang": "python"}, {"label": "Wejście", "value": note}]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-states", required=True)
    ap.add_argument("--out-survival", required=True)
    args = ap.parse_args()
    Path(args.out_states).write_text(json.dumps(_with_code(
        state_rows(), "z3/*/replay.jsonl, z3c/*/replay.jsonl, z4_probe.csv, z4/eta0.1/*/trial_log.jsonl")),
        encoding="utf-8")
    Path(args.out_survival).write_text(json.dumps(_with_code(
        survival_rows(), "z4_analysis.json (analysis/convergence_study.py)")), encoding="utf-8")


if __name__ == "__main__":
    main()
