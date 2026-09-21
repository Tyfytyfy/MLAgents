"""Does the loop produce value that the single best record hides?

Every iteration of a study run leaves a full program on disk (code_<iter>_<rev>.py).
The loop keeps only the record. An expert would average the strongest few. This script
measures, offline and without any LLM call, whether that averaging beats the record.

Protocol (same rule as report_eval): everything the loop did used the selection folds
(seed 42). Here we score on the REPORT seeds only, so the record and the ensemble face
identical fresh folds and the comparison carries no selection advantage for either.

For each (run, arm_seed, dataset):
  members  = successful iterations, distinct code, ranked by selection accuracy
  top1     = best member alone                       (the record, re-scored)
  top3     = soft vote (mean predict_proba) of top-3
  all      = soft vote of every member

Each member's prefix (imports, loading, feature engineering, model definition) is executed
once in an isolated process; the shared 10-fold split is applied to every member's own X.
Members whose prefix fails, or whose encoded target differs from the others, are skipped
and reported.

Usage:
  python -m analysis.history_ensemble --runs results/controller_study/20260829_212311 [...]
      [--k 3] [--seeds 7 13 21 99 123] [--out results/history_ensemble.jsonl]
"""

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

from mlagents.codegen.report_eval import REPORT_SEEDS

SUITE_DIR = Path("data/suites/cc18")
PREFIX_END = "# === MODEL_TRAINING_START ==="
HARNESS_TIMEOUT = 3600

HARNESS = r'''
import json, signal, sys, traceback, warnings
import numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold
warnings.filterwarnings("ignore")

spec = json.load(open("spec.json"))
members, skipped = [], []

def load_member(path, name):
    code = open(path, encoding="utf-8").read().split(spec["prefix_end"])[0]
    ns = {"__name__": "__member__"}
    def on_alarm(*_): raise TimeoutError("prefix too slow")
    signal.signal(signal.SIGALRM, on_alarm); signal.alarm(spec["member_timeout"])
    try:
        exec(compile(code, name, "exec"), ns)
    finally:
        signal.alarm(0)
    X, y, model = ns["X"], ns["y"], ns["model"]
    y = pd.Series(np.asarray(y)).astype(str)
    return X, y, model

for m in spec["members"]:
    try:
        X, y, model = load_member(m["path"], m["name"])
        members.append({**m, "X": X, "y": y, "model": model})
    except BaseException as exc:
        skipped.append({**m, "reason": f"{type(exc).__name__}: {str(exc)[:120]}"})

if not members:
    print(json.dumps({"error": "no member loaded", "skipped": skipped})); sys.exit(0)

# common target: same labels in the same row order for every member
codes0, uniques = pd.factorize(members[0]["y"], sort=True)
kept = []
for m in members:
    c, u = pd.factorize(m["y"], sort=True)
    if len(u) != len(uniques) or not np.array_equal(c, codes0):
        skipped.append({k: m[k] for k in ("name", "iteration", "selection")} | {"reason": "target encoding differs"})
    else:
        kept.append(m)
members = kept
y = codes0; n_classes = len(uniques)

def take(X, idx):
    return X.iloc[idx] if hasattr(X, "iloc") else X[idx]

def proba(model, Xte):
    if hasattr(model, "predict_proba"):
        p = model.predict_proba(Xte)
        full = np.zeros((len(Xte), n_classes))
        full[:, np.asarray(model.classes_, dtype=int)] = p
        return full
    pred = np.asarray(model.predict(Xte), dtype=int)
    return np.eye(n_classes)[pred]

results = {"members": [{k: m[k] for k in ("name", "iteration", "selection")} for m in members],
           "skipped": skipped, "seeds": {}}
k = spec["k"]
for seed in spec["seeds"]:
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=seed)
    P = np.zeros((len(members), len(y), n_classes))
    failed = set()
    for tr, te in skf.split(np.zeros(len(y)), y):
        for i, m in enumerate(members):
            if i in failed: continue
            try:
                est = clone(m["model"]).fit(take(m["X"], tr), y[tr])
                P[i, te] = proba(est, take(m["X"], te))
            except BaseException as exc:
                failed.add(i); results.setdefault("fold_failures", {})[m["name"]] = f"{type(exc).__name__}: {str(exc)[:100]}"
    ok = [i for i in range(len(members)) if i not in failed]
    if not ok: continue
    acc = lambda p: float((p.argmax(1) == y).mean())
    per_member = {members[i]["name"]: acc(P[i]) for i in ok}
    top = ok[:k]
    results["seeds"][str(seed)] = {
        "top1": acc(P[ok[0]]),
        f"top{k}": acc(P[top].mean(0)),
        "all": acc(P[ok].mean(0)),
        "n_all": len(ok),
        "per_member": per_member,
    }
print(json.dumps(results))
'''


def load_config(dataset: str) -> dict:
    cfg = yaml.safe_load(open(SUITE_DIR / dataset / "config.yaml", encoding="utf-8"))
    cfg["_csv"] = SUITE_DIR / dataset / cfg["dataset_path"]
    return cfg


def collect_members(sol_dir: Path) -> list[dict]:
    """Successful iterations with distinct code, best selection score first."""
    seen, members = set(), []
    for mf in sorted(sol_dir.glob("metrics_iteration_*.json")):
        it = int(re.search(r"(\d+)", mf.name).group(1))
        rec = json.load(open(mf, encoding="utf-8"))
        acc = (rec.get("metrics") or {}).get("accuracy")
        if rec.get("status") != "success" or acc is None:
            continue
        codes = sorted(sol_dir.glob(f"code_{it}_*.py"), key=lambda p: int(p.stem.split("_")[-1]))
        if not codes:
            continue
        path = codes[-1]
        text = path.read_text(encoding="utf-8")
        if PREFIX_END not in text:
            continue
        key = text.split(PREFIX_END)[0]
        if key in seen:
            continue
        seen.add(key)
        members.append({"name": path.name, "iteration": it, "selection": float(acc), "path": str(path.resolve())})
    return sorted(members, key=lambda m: -m["selection"])


def evaluate(members: list[dict], csv: Path, k: int, seeds, member_timeout: int) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "data.csv").write_bytes(csv.read_bytes())
        (tmp / "harness.py").write_text(HARNESS, encoding="utf-8")
        (tmp / "spec.json").write_text(json.dumps({
            "members": members, "k": k, "seeds": list(seeds),
            "prefix_end": PREFIX_END, "member_timeout": member_timeout}), encoding="utf-8")
        try:
            r = subprocess.run([sys.executable, "harness.py"], cwd=tmp, capture_output=True,
                               text=True, timeout=HARNESS_TIMEOUT)
        except subprocess.TimeoutExpired:
            return {"error": "harness timeout"}
    if r.returncode != 0:
        return {"error": (r.stderr.strip().splitlines() or ["?"])[-1][:200]}
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("{")]
    return json.loads(line[-1]) if line else {"error": "no output"}


def summarize(res: dict, k: int) -> dict:
    seeds = res.get("seeds") or {}
    if not seeds:
        return {}
    import numpy as np
    out = {}
    for key in ("top1", f"top{k}", "all"):
        vals = [s[key] for s in seeds.values()]
        out[key] = round(float(np.mean(vals)), 4)
        out[key + "_std"] = round(float(np.std(vals)), 4)
    out["n_members"] = len(res["members"])
    out["n_skipped"] = len(res.get("skipped") or [])
    out["gain_topk"] = round(out[f"top{k}"] - out["top1"], 4)
    out["gain_all"] = round(out["all"] - out["top1"], 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(REPORT_SEEDS))
    ap.add_argument("--member-timeout", type=int, default=900)
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--out", default="results/history_ensemble.jsonl")
    args = ap.parse_args()
    assert 42 not in args.seeds, "seed 42 is the selection seed"

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for run in args.runs:
        run = Path(run)
        for arm_dir in sorted((run / "solutions").iterdir()):
            for sol_dir in sorted(arm_dir.iterdir()):
                dataset = sol_dir.name
                if args.datasets and dataset not in args.datasets:
                    continue
                members = collect_members(sol_dir)
                if len(members) < 2:
                    print(f"{run.name}/{arm_dir.name}/{dataset}: {len(members)} member(s), skipped")
                    continue
                cfg = load_config(dataset)
                res = evaluate(members, cfg["_csv"], args.k, args.seeds, args.member_timeout)
                summ = summarize(res, args.k)
                row = {"run": run.name, "arm_seed": arm_dir.name, "dataset": dataset,
                       "candidates": len(members), **summ,
                       "skipped": res.get("skipped"), "error": res.get("error"),
                       "per_seed": res.get("seeds")}
                rows.append(row)
                with open(out, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                if summ:
                    print(f"{run.name}/{arm_dir.name}/{dataset}: members {summ['n_members']}/{len(members)} "
                          f"top1 {summ['top1']:.4f}  top{args.k} {summ[f'top{args.k}']:.4f} ({summ['gain_topk']:+.4f})  "
                          f"all {summ['all']:.4f} ({summ['gain_all']:+.4f})")
                else:
                    print(f"{run.name}/{arm_dir.name}/{dataset}: FAILED {res.get('error')} "
                          f"skipped={[(s['name'], s['reason']) for s in (res.get('skipped') or [])][:3]}")
    print(f"\nrows written: {len(rows)} -> {out}")


if __name__ == "__main__":
    main()
