"""Powtorki z zamrozonego stanu (zadanie 0.5): estymacja epsilon(s, k) i p(s, k) z Tw.2.

Stan s to zapis z `--snapshot-states` (mlagents/control/state_snapshot.py): lider, historia
i maska w chwili, gdy sterownik wybral akcje. Z tego stanu skladamy wiele NIEZALEZNYCH
zamowien akcji k - kazde przechodzi te same petle co w przebiegu (kontrakt, ponowna proba
po duplikacie, debugger) i konczy sie tam, gdzie przebieg poszedlby do walidacji.

Na zamowienie zapisujemy:
    compliant   czy wykonano zamowiona akcje wzgledem lidera (epsilon)
    improved    sukces z kroku 2 dowodu Tw.2: wynik >= min(lider + delta, cel); bez --target
                jak w pilotazu Z3: wynik > lider + delta
    improved_strict  zawsze wynik > lider + delta (definicja pilotazu Z3, do porownan)
    executed    czy kod dal wynik
    duplicate   czy zamowienie skonczylo sie duplikatem

Tryb dwuetapowy (Z3): etap 1 - kazda akcja n1 razy, tylko do wskazania `top` najlepszych;
etap 2 - te akcje n2 razy na SWIEZYCH ziarnach (replay_index za etapem 1), wiec dolne granice
licza sie z poprawka Bonferroniego tylko na komorki etapu 2.

Przy temperaturze 0 kazde zamowienie z tego samego stanu daje ten sam pierwszy kod - wtedy
p(s, k) jest 0 albo 1 i to jest wlasnie kanal F0 (K1a). Probkowanie wymaga --temperature > 0.

    python -m experiments.replay_state STAN.pkl.gz --out results/replay/x --two-stage 30 150

Zrownoleglenie (--shard LO HI): proces liczy tylko zamowienia etapu 2 o indeksach [LO, HI) i nie
zapisuje summary.json. Ziarno zamowienia zalezy od indeksu, nie od procesu, a zamowienia sa rozlaczne, wiec
rozklad wyniku jest ten sam co przy jednym procesie (bez gwarancji bitowej powtarzalnosci LLM); po zlaczeniu plikow replay.jsonl uruchomienie bez --shard tylko podsumowuje.
"""

import argparse
import copy
import glob
import json
import os
import re
import shutil

from mlagents.agents.code_execution_agent import get_solutions_dir
from mlagents.control.base import STRATEGIES
from mlagents.control.compliance_log import LOG_NAME
from mlagents.control.state_snapshot import load_snapshot
from mlagents.workflow import create_replay_workflow

RESULTS = "replay.jsonl"
DELTA = 0.005   # poprawa jak w programie badan: P(poprawa >= 0,005 | wykonano)


def _copy_history(src: str, dst: str, iteration: int) -> None:
    """Pliki, z ktorych wykonawca i log zgodnosci czytaja lidera i historie - sprzed iteracji."""
    os.makedirs(dst, exist_ok=True)
    for f in glob.glob(os.path.join(src, "*")):
        name = os.path.basename(f)
        m = re.match(r"(?:code|metrics_iteration)_(\d+)", name)
        if m and int(m.group(1)) >= iteration:
            continue
        if os.path.isfile(f) and name != LOG_NAME:
            shutil.copy2(f, dst)
    # dziennik prob tylko do biezacej iteracji, zeby pomiar nie widzial przyszlosci
    trial = os.path.join(src, "trial_log.jsonl")
    if os.path.exists(trial):
        with open(trial) as fi, open(os.path.join(dst, "trial_log.jsonl"), "w") as fo:
            for line in fi:
                if json.loads(line).get("iteration", 0) < iteration:
                    fo.write(line)


def _cleanup(dst: str, iteration: int) -> None:
    """Zostaje tylko to, co powstalo w zamowieniu: kod, metryki i logi tej iteracji."""
    for f in glob.glob(os.path.join(dst, "*")):
        name = os.path.basename(f)
        m = re.match(r"(?:code|metrics_iteration)_(\d+)", name)
        if m and int(m.group(1)) < iteration:
            os.remove(f)


def improved(acc: float | None, leader_acc: float | None, delta: float = DELTA,
             target: float | None = None) -> bool:
    """Sukces jak w kroku 2 dowodu Tw.2: lider rosnie co najmniej do min(lider + delta, cel).

    Bez celu zostaje definicja pilotazu Z3 (wynik > lider + delta), ktora przy stanach tuz pod
    celem zada wiecej, niz wymaga twierdzenie (dok. 19, odstepstwo 10.11.2026).
    """
    if acc is None or leader_acc is None:
        return False
    if target is None:
        return acc > leader_acc + delta
    return acc >= min(leader_acc + delta, target)


def outcome(final: dict, run_dir: str, iteration: int, leader_acc: float | None,
            delta: float = DELTA, target: float | None = None) -> dict:
    """Wynik jednego zamowienia z koncowego stanu i logow w katalogu zamowienia."""
    trials = [t for t in final.get("trial_log") or [] if t.get("iteration") == iteration]
    ok = [t for t in trials if t.get("status") == "success"]
    last = ok[-1] if ok else (trials[-1] if trials else {})
    comp = []
    path = os.path.join(run_dir, LOG_NAME)
    if os.path.exists(path):
        comp = [r for r in map(json.loads, open(path)) if r.get("iteration") == iteration]
    rec_for_exec = next((r for r in reversed(comp) if r.get("revision") == last.get("revision")),
                        comp[-1] if comp else {})
    acc = last.get("accuracy") if ok else None
    return {
        "executed": bool(ok),
        "accuracy": acc,
        "leader_accuracy": leader_acc,
        "target": target,
        "improved": bool(ok) and improved(acc, leader_acc, delta, target),
        "improved_strict": bool(ok) and improved(acc, leader_acc, delta),
        "compliant": rec_for_exec.get("compliant"),
        "duplicate": bool(comp and comp[-1].get("duplicate") and not ok),
        "status": last.get("status") or ("duplicate" if comp and comp[-1].get("duplicate") else "none"),
        "fingerprint": last.get("fingerprint"),
        "generations": [{k: r.get(k) for k in ("revision", "temperature", "seed", "duplicate",
                                                "compliant", "executed")} for r in comp],
    }


def replay_once(snapshot: dict, action: str, index: int, temperature: float, out: str,
                generator: str = "prompt", target: float | None = None) -> dict:
    st = copy.deepcopy(snapshot)
    it = st["iteration_count"]
    src = get_solutions_dir(snapshot)
    base = os.path.join(out, "runs", f"{action}_{index}")
    st.update(change_focus=action, replay_index=index, generator_temperature=temperature,
              solutions_base_dir=base, snapshot_states=False, contract_attempts=0)
    run_dir = get_solutions_dir(st)
    _copy_history(src, run_dir, it)
    final = create_replay_workflow(generator).invoke(st, {"recursion_limit": 60})
    rec = outcome(final, run_dir, it, (snapshot.get("current_best_solution") or {}).get("accuracy"),
                  target=target)
    _cleanup(run_dir, it)
    return {"action": action, "index": index, "iteration": it, "temperature": temperature, **rec}


def lower_bound(k: int, n: int, alpha: float) -> float:
    """Jednostronna dolna granica Cloppera-Pearsona."""
    from scipy.stats import beta
    return 0.0 if k == 0 else float(beta.ppf(alpha, k, n - k + 1))


def in_shard(stage: int, index: int, shard: tuple[int, int] | None) -> bool:
    """Czy zamowienie nalezy do tego procesu: --shard zaweza tylko etap 2."""
    return shard is None or stage != 2 or shard[0] <= index < shard[1]


def summarize(rows: list[dict], alpha: float = 0.05, cells: int = 1) -> dict:
    out = {}
    for a in sorted({r["action"] for r in rows}):
        rr = [r for r in rows if r["action"] == a]
        n = len(rr)
        imp = sum(r["improved"] for r in rr)
        comp = sum(bool(r["compliant"]) for r in rr)
        out[a] = {"n": n, "p_hat": imp / n, "eps_hat": comp / n,
                  "p_lb": lower_bound(imp, n, alpha / cells),
                  "eps_lb": lower_bound(comp, n, alpha / cells),
                  "executed": sum(r["executed"] for r in rr) / n,
                  "duplicate": sum(r["duplicate"] for r in rr) / n}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("snapshot")
    ap.add_argument("--out", required=True)
    ap.add_argument("--actions", nargs="+", default=STRATEGIES)
    ap.add_argument("--n", type=int, default=30, help="zamowien na akcje (tryb jednoetapowy)")
    ap.add_argument("--two-stage", nargs=2, type=int, metavar=("N1", "N2"))
    ap.add_argument("--top", type=int, default=2)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--cells", type=int, default=1, help="liczba komorek do poprawki Bonferroniego")
    ap.add_argument("--generator", choices=["prompt", "tools"], default="prompt")
    ap.add_argument("--target", type=float, help="cel y* stanu; sukces = wynik >= min(lider + delta, y*)")
    ap.add_argument("--shard", nargs=2, type=int, metavar=("LO", "HI"),
                    help="tylko zamowienia etapu 2 o indeksach [LO, HI); bez podsumowania")
    args = ap.parse_args()
    if args.shard and not args.two_stage:
        ap.error("--shard dziala tylko z --two-stage (zaweza etap 2)")

    snapshot = load_snapshot(args.snapshot)
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, RESULTS)
    done = {}
    if os.path.exists(path):
        for r in map(json.loads, open(path)):
            done[(r["stage"], r["action"], r["index"])] = r

    def run(stage: int, actions: list[str], n: int, offset: int) -> list[dict]:
        rows = []
        for a in actions:
            for j in range(offset, offset + n):
                key = (stage, a, j)
                if not in_shard(stage, j, args.shard):
                    continue
                if key not in done:   # wznawianie po przerwaniu bez powtorzen
                    rec = {"stage": stage, "snapshot": args.snapshot,
                           **replay_once(snapshot, a, j, args.temperature, args.out, args.generator,
                                       args.target)}
                    with open(path, "a") as f:
                        f.write(json.dumps(rec) + "\n")
                    done[key] = rec
                rows.append(done[key])
        return rows

    if args.two_stage:
        n1, n2 = args.two_stage
        s1 = summarize(run(1, args.actions, n1, 0))
        top = sorted(s1, key=lambda a: (s1[a]["p_hat"], s1[a]["eps_hat"]), reverse=True)[:args.top]
        print("etap 1:", json.dumps(s1, indent=1), "\nwskazane:", top)
        rows2 = run(2, top, n2, n1)
        if args.shard:
            print("shard", args.shard, "gotowy:", len(rows2), "zamowien")
            return
        result = summarize(rows2, cells=args.cells)
    else:
        result = summarize(run(1, args.actions, args.n, 0), cells=args.cells)
    print(json.dumps(result, indent=1))
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
