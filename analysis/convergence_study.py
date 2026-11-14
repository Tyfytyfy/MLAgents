"""Analiza Z4 według planu z dok. 19: cele względem b(d, s), τ, równoważność kosztu η, H3.

    python -m analysis.convergence_study --runs results/controller_study/z4 \
        --probe results/controller_study/z4_probe.csv --out results/controller_study/z4_analysis.json

Jednostką niezależną jest ziarno w obrębie zbioru. Przedziały: bootstrap ziaren stratyfikowany
po zbiorze, ramiona jednego ziarna losowane razem.
"""

import argparse
import csv
import glob
import json
import os
from collections import defaultdict

import numpy as np
from scipy import stats

DELTA = 0.005
STEPS = (1, 2, 4)
HORIZON = 25
EQUIVALENCE_MARGIN = 0.01
N_BOOT = 10000


def time_to_target(leader_path: list[tuple[int, float]], target: float,
                   horizon: int = HORIZON) -> tuple[int, bool]:
    """(τ, czy osiągnięto). Iteracje liczone od 1, bez osiągnięcia celu τ jest ucięte w horyzoncie."""
    for iteration, value in leader_path:
        if value >= target and iteration + 1 <= horizon:
            return iteration + 1, True
    return horizon, False


def leader_path(trials: list[dict]) -> list[tuple[int, float]]:
    """Lider po każdej udanej próbie: najlepszy dotychczasowy wynik selekcji."""
    path, best = [], None
    for trial in trials:
        if trial.get("status") == "success" and trial.get("accuracy") is not None:
            best = trial["accuracy"] if best is None else max(best, trial["accuracy"])
            path.append((trial["iteration"], best))
    return path


def clopper_pearson(successes: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    low = 0.0 if successes == 0 else stats.beta.ppf(alpha / 2, successes, n - successes + 1)
    high = 1.0 if successes == n else stats.beta.ppf(1 - alpha / 2, successes + 1, n - successes)
    return float(low), float(high)


def survival_curve(times: list[int], reached: list[bool], horizon: int = HORIZON) -> list[float]:
    """Kaplan–Meier: S(t) dla t = 1..horizon."""
    times, reached = np.asarray(times), np.asarray(reached, dtype=bool)
    survival, curve = 1.0, []
    for t in range(1, horizon + 1):
        at_risk = int((times >= t).sum())
        events = int(((times == t) & reached).sum())
        if at_risk:
            survival *= 1 - events / at_risk
        curve.append(survival)
    return curve


def bootstrap_pairs(diffs: dict[str, list[float]], n_boot: int = N_BOOT, seed: int = 0) -> np.ndarray:
    """Średnia różnic par po zbiorach; ziarna losowane w obrębie zbioru, zbiory stałe."""
    rng = np.random.default_rng(seed)
    per_dataset = [np.asarray(v) for v in diffs.values() if len(v)]
    out = np.zeros(n_boot)
    for values in per_dataset:
        idx = rng.integers(0, len(values), size=(n_boot, len(values)))
        out += values[idx].mean(axis=1)
    return out / len(per_dataset)


def summarize_clustered(groups: dict[str, dict[int, list[float]]], n_boot: int = N_BOOT, seed: int = 0) -> dict:
    """Jak summarize_difference, ale losujemy ziarna razem ze wszystkimi ich ramionami (plan §3):
    ramiona jednego ziarna dzielą sondę i podział, więc nie są niezależne (recenzja krytyka 14.11)."""
    rng = np.random.default_rng(seed)
    per = [[np.asarray(v) for v in by_seed.values()] for by_seed in groups.values() if by_seed]
    point = float(np.mean([np.mean(np.concatenate(g)) for g in per]))
    boot = np.zeros(n_boot)
    for g in per:
        idx = rng.integers(0, len(g), size=(n_boot, len(g)))
        boot += np.array([np.mean(np.concatenate([g[i] for i in row])) for row in idx])
    boot /= len(per)
    p = 2 * min((boot <= 0).mean(), (boot >= 0).mean())
    return {"mean_difference": point, "ci95": [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))],
            "p_two_sided": float(min(1.0, max(p, 1 / n_boot))),
            "n_pairs": sum(len(v) for g in groups.values() for v in g.values()),
            "n_seeds": sum(len(g) for g in groups.values()), "resampling": "ziarna z ramionami"}


def summarize_difference(diffs: dict[str, list[float]]) -> dict:
    boot = bootstrap_pairs(diffs)
    point = float(np.mean([np.mean(v) for v in diffs.values() if len(v)]))
    p = 2 * min((boot <= 0).mean(), (boot >= 0).mean())
    return {"mean_difference": point, "ci95": [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))],
            "p_two_sided": float(min(1.0, max(p, 1 / N_BOOT))), "n_pairs": sum(len(v) for v in diffs.values())}


def equivalence_test(diffs: dict[str, list[float]], margin: float = EQUIVALENCE_MARGIN) -> dict:
    """TOST: równoważność, gdy obie jednostronne hipotezy o przekroczeniu marginesu są odrzucone."""
    boot = bootstrap_pairs(diffs)
    p = max((boot <= -margin).mean(), (boot >= margin).mean())
    return {"mean_difference": float(np.mean([np.mean(v) for v in diffs.values() if len(v)])),
            "ci90": [float(np.quantile(boot, .05)), float(np.quantile(boot, .95))], "margin": margin,
            "p_tost": float(max(p, 1 / N_BOOT)), "n_pairs": sum(len(v) for v in diffs.values())}


def holm(pvalues: dict[str, float], alpha: float = 0.05) -> dict[str, dict]:
    ordered = sorted(pvalues, key=pvalues.get)
    out, adjusted = {}, 0.0
    for rank, name in enumerate(ordered):
        adjusted = max(adjusted, min(1.0, (len(ordered) - rank) * pvalues[name]))
        out[name] = {"p": pvalues[name], "p_holm": adjusted, "rejected": adjusted < alpha}
    return out


def load_backfill(path: str | None) -> dict:
    """Wyniki testowe uzupełnione po przebiegu (dok. 19 §1): (zbiór, η, ziarno) -> accuracy."""
    if not path or not os.path.exists(path):
        return {}
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row.get("test"):
                out[(row["dataset"], str(row["eta"]), int(row["seed"]))] = row["test"]["accuracy"]
    return out


def load_runs(root: str, backfill: dict | None = None) -> list[dict]:
    runs = []
    # posortowane: kolejność glob zależy od systemu plików, a bootstrap od kolejności przebiegów
    for path in sorted(glob.glob(os.path.join(root, "eta*", "*", "seed*", "runs_*.jsonl"))):
        parts = os.path.normpath(path).split(os.sep)
        with open(path, encoding="utf-8") as f:
            record = json.loads(f.readline())
        if record.get("status") != "success":
            continue
        logs = glob.glob(os.path.join(os.path.dirname(path), "solutions", "*", "*", "trial_log.jsonl"))
        if not logs:
            continue
        with open(logs[0], encoding="utf-8") as f:
            trials = [json.loads(line) for line in f]
        path_ = leader_path(trials)
        key = (parts[-3], parts[-4][3:], int(parts[-2][4:]))
        if record.get("test_accuracy") is None and backfill and key in backfill:
            record = {**record, "test_accuracy": backfill[key], "test_backfilled": True}
        if path_:
            runs.append({"eta": parts[-4][3:], "dataset": parts[-3], "seed": int(parts[-2][4:]),
                         "record": record, "path": path_})
    return runs


def paired(runs_by_key: dict, arm_a: str, arm_b: str, value) -> dict[str, list[float]]:
    diffs = defaultdict(list)
    for (dataset, seed), arms in sorted(runs_by_key.items()):
        if arm_a in arms and arm_b in arms:
            a, b = value(arms[arm_a]), value(arms[arm_b])
            if a is not None and b is not None:
                diffs[dataset].append(a - b)
    return dict(diffs)


def analyze(runs: list[dict], probe: dict) -> dict:
    by_key = defaultdict(dict)
    usable = [r for r in runs if (r["dataset"], r["seed"]) in probe]
    for run in usable:
        by_key[(run["dataset"], run["seed"])][run["eta"]] = run

    def tau(run, steps):
        return time_to_target(run["path"], probe[(run["dataset"], run["seed"])]["selection_score"] + steps * DELTA)

    h1 = {}
    groups = defaultdict(list)
    for run in usable:
        groups[(run["dataset"], run["eta"])].append(run)
    for (dataset, eta), group in sorted(groups.items()):
        row = {"n": len(group)}
        for steps in STEPS:
            pairs = [tau(run, steps) for run in group]
            hits = sum(reached for _, reached in pairs)
            row[f"m{steps}"] = {"reached": hits, "ci95": clopper_pearson(hits, len(group)),
                                "survival": survival_curve([t for t, _ in pairs], [r for _, r in pairs])}
        h1[f"{dataset}|eta={eta}"] = row

    test = lambda run: run["record"].get("test_accuracy")
    selection = lambda run: run["path"][-1][1]
    rmst = lambda run: tau(run, 2)[0]  # ucięcie tylko w T, więc RMST to średnia z min(τ, T)
    h2 = equivalence_test(paired(by_key, "0.1", "0", test))
    h3_rmst = summarize_difference(paired(by_key, "0.1", "1", rmst))
    h3_selection = summarize_difference(paired(by_key, "0.1", "1", selection))
    h3_test = summarize_difference(paired(by_key, "0.1", "1", test))  # obok, poza rodziną

    gains = defaultdict(list)
    gains_by_seed = defaultdict(lambda: defaultdict(list))
    for run in usable:
        if test(run) is not None:
            gains[run["dataset"]].append(test(run) - probe[(run["dataset"], run["seed"])]["test_score"])
            gains_by_seed[run["dataset"]][run["seed"]].append(
                test(run) - probe[(run["dataset"], run["seed"])]["test_score"])

    return {"n_runs": len(usable),
            "H1": h1,
            "H2_floor_cost_test": h2,
            "H3_rmst_m2": h3_rmst,
            "H3_selection": h3_selection,
            "H3_test_side_note": h3_test,
            "family_holm": holm({"H2": h2["p_tost"], "H3_rmst": h3_rmst["p_two_sided"],
                                 "H3_selection": h3_selection["p_two_sided"]}),
            "test_gain_over_probe": summarize_clustered({d: dict(v) for d, v in gains_by_seed.items()}),
            "test_gain_over_probe_runs_resampled_old": summarize_difference(dict(gains)),
            "test_gain_per_dataset": {d: {"mean": float(np.mean(v)), "n": len(v)} for d, v in gains.items()}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--probe", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--backfill", default=None, help="jsonl z uzupełnionymi wynikami testowymi")
    ap.add_argument("--exclude", nargs="*", default=[], metavar="ZBIOR|ETA|ZIARNO",
                    help="przebiegi wyłączone z analizy (odstępstwo w dok. 19), np. steel-plates-fault|1|13")
    args = ap.parse_args()
    with open(args.probe, encoding="utf-8") as f:
        probe = {(r["dataset"], int(r["split_seed"])): {"selection_score": float(r["selection_score"]),
                                                        "test_score": float(r["test_score"])}
                 for r in csv.DictReader(f)}
    runs = load_runs(args.runs, load_backfill(args.backfill))
    excluded = {tuple(x.split("|")) for x in args.exclude}
    runs = [r for r in runs if (r["dataset"], r["eta"], str(r["seed"])) not in excluded]
    result = analyze(runs, probe)
    result["excluded_runs"] = sorted("|".join(x) for x in excluded)
    result["backfilled_tests"] = sum(bool(r["record"].get("test_backfilled")) for r in runs)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({k: v for k, v in result.items() if k != "H1"}, indent=2))


if __name__ == "__main__":
    main()
