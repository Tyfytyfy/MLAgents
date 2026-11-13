"""Z-przewidywanie (dok. 19): czy sufit katalogu G przewiduje dojście do celu w Z4.

Predyktor C(d, s) to najlepszy wynik selekcji z n losowań katalogu (`catalog_search.py`), liczony bez
danych Z4. Wynik to dojście lidera do y* = b + m·Δ w horyzoncie 25, liczone tym samym kodem co H1
(`convergence_study.load_runs`, `time_to_target`). Test główny jest warstwowy po zbiorze, bo
różnice między zbiorami wie już zapas z przesiewu (A5).

    python -m analysis.prediction_test --catalog results/controller_study/catalog/zp \
        --runs results/controller_study/z4 --probe results/controller_study/z4_probe.csv \
        --screen results/screen_cc18_v1.csv --out results/controller_study/prediction_test.json
"""

import argparse
import csv
import glob
import json
import os
import re

import numpy as np
from scipy import stats

from analysis.convergence_study import DELTA, HORIZON, load_runs, time_to_target

STEPS = (1, 2, 4)
MAIN_STEP = 2
MAIN_ETA = "0.1"
TOL = 1e-9
SEEN = {("balance-scale", 13), ("mfeat-fourier", 11), ("steel-plates-fault", 14), ("vehicle", 17)}
N_BOOT = 10000
LOOP_BUDGET = 25


# ---------------------------------------------------------------- predyktory

def expected_max(scores: list[float], k: int) -> float:
    """Oczekiwane maksimum k losowań ze zwracaniem z rozkładu empirycznego."""
    s = np.sort(np.asarray(scores, dtype=float))
    n = len(s)
    i = np.arange(1, n + 1)
    return float(np.sum(s * ((i / n) ** k - ((i - 1) / n) ** k)))


def cp_lower(k: int, n: int, alpha: float = 0.05) -> float:
    return 0.0 if k == 0 else float(stats.beta.ppf(alpha, k, n - k + 1))


def load_catalog(directory: str) -> dict[tuple[str, int], list[float]]:
    out = {}
    for path in glob.glob(os.path.join(directory, "*_s*.csv")):
        m = re.match(r"(.+)_s(\d+)\.csv$", os.path.basename(path))
        rows = sorted(csv.DictReader(open(path, encoding="utf-8")), key=lambda r: int(r["draw"]))
        out[(m.group(1), int(m.group(2)))] = [float(r["score"]) for r in rows]
    return out


def ceiling_features(scores: list[float]) -> dict:
    arr = np.asarray(scores)
    return {"n": len(scores), "C": float(arr.max()), "argmax_draw": int(arr.argmax()),
            "C100": float(arr[:100].max()), "C200": float(arr[:200].max()),
            "emax25": expected_max(scores, LOOP_BUDGET)}


# ---------------------------------------------------------------- testy

def stratified_exact(strata: list[tuple[int, int, int, int]]) -> dict:
    """Warunkowy dokładny test warstwowy (CMH dokładny), jednostronny.

    Warstwa: (a, b, c, d) = (pred i doszedł, pred i nie, brak pred i doszedł, brak pred i nie).
    Statystyka S = Σ a_k; przy H0 a_k ma rozkład hipergeometryczny przy ustalonych brzegach,
    warstwy niezależne, więc rozkład S to splot. p = P(S ≥ S_obs).
    """
    dist = np.array([1.0])
    lo_total, s_obs, informative = 0, 0, 0
    for a, b, c, d in strata:
        n_pred, n_reach, total = a + b, a + c, a + b + c + d
        lo, hi = max(0, n_pred + n_reach - total), min(n_pred, n_reach)
        s_obs += a
        if lo == hi:            # warstwa bez zmienności: nie niesie informacji
            lo_total += lo
            continue
        informative += 1
        pmf = stats.hypergeom.pmf(np.arange(lo, hi + 1), total, n_reach, n_pred)
        dist = np.convolve(dist, pmf)
        lo_total += lo
    idx = s_obs - lo_total
    p = float(dist[idx:].sum()) if informative else None
    return {"S_obs": s_obs, "informative_strata": informative, "p_one_sided": p}


def auc(score: np.ndarray, label: np.ndarray) -> float | None:
    pos, neg = score[label == 1], score[label == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    greater = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(greater / (len(pos) * len(neg)))


def within_auc(rows: list[dict], key: str) -> float | None:
    vals = []
    for d in sorted({r["dataset"] for r in rows}):
        rr = [r for r in rows if r["dataset"] == d]
        a = auc(np.array([r[key] for r in rr]), np.array([int(r["reached"]) for r in rr]))
        if a is not None:
            vals.append(a)
    return float(np.mean(vals)) if vals else None


def boot_ci(rows: list[dict], fn, seed: int = 0) -> list[float] | None:
    """Bootstrap ziaren w obrębie zbioru (zbiory stałe)."""
    rng = np.random.default_rng(seed)
    by = {}
    for r in rows:
        by.setdefault(r["dataset"], []).append(r)
    vals = []
    for _ in range(N_BOOT):
        sample = [rr[i] for rr in by.values() for i in rng.integers(0, len(rr), len(rr))]
        v = fn(sample)
        if v is not None:
            vals.append(v)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else None


def table(rows: list[dict], pred_key: str) -> dict:
    a = sum(r[pred_key] and r["reached"] for r in rows)
    b = sum(r[pred_key] and not r["reached"] for r in rows)
    c = sum((not r[pred_key]) and r["reached"] for r in rows)
    d = sum((not r[pred_key]) and not r["reached"] for r in rows)
    fisher = stats.fisher_exact([[a, b], [c, d]], alternative="greater")[1] if (a + b) and (c + d) else None
    strata = []
    for ds in sorted({r["dataset"] for r in rows}):
        rr = [r for r in rows if r["dataset"] == ds]
        strata.append((sum(r[pred_key] and r["reached"] for r in rr), sum(r[pred_key] and not r["reached"] for r in rr),
                       sum((not r[pred_key]) and r["reached"] for r in rr), sum((not r[pred_key]) and not r["reached"] for r in rr)))
    return {"pred_reached": a, "pred_not": b, "nopred_reached": c, "nopred_not": d,
            "sensitivity": a / (a + c) if a + c else None, "specificity": d / (b + d) if b + d else None,
            "violations_rule": c, "fisher_one_sided": fisher, "stratified": stratified_exact(strata)}


def mcnemar(rows: list[dict], key1: str, key2: str) -> dict:
    ok1 = [r[key1] == r["reached"] for r in rows]
    ok2 = [r[key2] == r["reached"] for r in rows]
    b01 = sum(x and not y for x, y in zip(ok1, ok2))
    b10 = sum(y and not x for x, y in zip(ok1, ok2))
    n = b01 + b10
    p = float(stats.binomtest(b01, n, 0.5).pvalue) if n else None
    return {"only_first_correct": b01, "only_second_correct": b10, "p_two_sided": p}


# ---------------------------------------------------------------- dane

def build_rows(catalog, runs, probe, screen, step: int, eta: str) -> list[dict]:
    rows = []
    for (d, s), scores in sorted(catalog.items()):
        run = next((r for r in runs if r["dataset"] == d and r["seed"] == s and r["eta"] == eta), None)
        if run is None or (d, s) not in probe:
            continue
        y = probe[(d, s)] + step * DELTA
        _, reached = time_to_target(run["path"], y, HORIZON)
        f = ceiling_features(scores)
        hits = sum(v >= y - TOL for v in scores)
        gap = screen.get(d)
        rows.append({
            "dataset": d, "seed": s, "target": y, "reached": bool(reached), "seen": (d, s) in SEEN, **f,
            "C_minus_y": f["C"] - y, "emax25_minus_y": f["emax25"] - y,
            "pred_C": f["C"] >= y - TOL, "pred_emax25": f["emax25"] >= y - TOL,
            "p_G": hits / len(scores), "p_G_lb": cp_lower(hits, len(scores)), "pred_pG": cp_lower(hits, len(scores)) > 0,
            "gap": gap, "gap_minus_mdelta": None if gap is None else gap - step * DELTA,
            "pred_gap": gap is not None and gap >= step * DELTA - TOL,
            "pred_half_gap": gap is not None and gap / 2 >= step * DELTA - TOL,
        })
    return rows


def violations_all_arms(catalog, runs, probe, step: int) -> list[dict]:
    out = []
    for r in runs:
        key = (r["dataset"], r["seed"])
        if key not in catalog or key not in probe:
            continue
        y = probe[key] + step * DELTA
        C = max(catalog[key])
        tau, reached = time_to_target(r["path"], y, HORIZON)
        if reached and C < y - TOL:
            out.append({"dataset": key[0], "seed": key[1], "eta": r["eta"], "tau": tau, "C": C, "target": y,
                        "leader_final": r["path"][-1][1]})
    return out


def analyze(catalog, runs, probe, screen) -> dict:
    result = {"saturation": {f"{d}|{s}": {k: v for k, v in ceiling_features(sc).items()}
                             for (d, s), sc in sorted(catalog.items())}}
    for step in STEPS:
        for eta in ("0", "0.1", "1"):
            rows = build_rows(catalog, runs, probe, screen, step, eta)
            if not rows:
                continue
            block = {"n_pairs": len(rows), "rows": rows}
            for key in ("pred_C", "pred_emax25", "pred_pG", "pred_gap", "pred_half_gap"):
                block[key] = table(rows, key)
            block["mcnemar_C_vs_gap"] = mcnemar(rows, "pred_C", "pred_gap")
            lab = np.array([int(r["reached"]) for r in rows])
            block["auc_C"] = auc(np.array([r["C_minus_y"] for r in rows]), lab)
            block["auc_gap"] = auc(np.array([r["gap_minus_mdelta"] for r in rows]), lab)
            block["within_auc_C"] = within_auc(rows, "C_minus_y")
            if step == MAIN_STEP and eta == MAIN_ETA:
                block["within_auc_C_ci95"] = boot_ci(rows, lambda rr: within_auc(rr, "C_minus_y"))
                unseen = [r for r in rows if not r["seen"]]
                block["unseen_44"] = {"n_pairs": len(unseen), "pred_C": table(unseen, "pred_C")}
                block["by_dataset"] = {d: {"pairs": len([r for r in rows if r["dataset"] == d]),
                                           "pred_C": sum(r["pred_C"] for r in rows if r["dataset"] == d),
                                           "reached": sum(r["reached"] for r in rows if r["dataset"] == d)}
                                       for d in sorted({r["dataset"] for r in rows})}
            result[f"m{step}|eta={eta}"] = block
        result[f"violations_all_arms_m{step}"] = violations_all_arms(catalog, runs, probe, step)
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--probe", required=True)
    ap.add_argument("--screen", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    probe = {(r["dataset"], int(r["split_seed"])): float(r["selection_score"])
             for r in csv.DictReader(open(args.probe, encoding="utf-8"))}
    screen = {r["dataset"]: float(r["gap"]) for r in csv.DictReader(open(args.screen, encoding="utf-8"))
              if r.get("gap") not in (None, "")}
    result = analyze(load_catalog(args.catalog), load_runs(args.runs), probe, screen)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1, default=float)
    main_block = result.get(f"m{MAIN_STEP}|eta={MAIN_ETA}", {})
    print(json.dumps({k: main_block.get(k) for k in ("n_pairs", "pred_C", "mcnemar_C_vs_gap", "within_auc_C",
                                                     "within_auc_C_ci95", "unseen_44")}, indent=1, default=float))


if __name__ == "__main__":
    main()
