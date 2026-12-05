"""Analiza zapowiedziana w docs/worldcist/protokol.md. Wszystkie liczby artykułu pochodzą z tego skryptu.

Jednostką wnioskowania jest zbiór bazowy (6). Wnioski są warunkowe na te zbiory, modele i tę obudowę.

    python -m experiments.worldcist.analyze --suite S --out O --baseline O/baseline.json --json O/analysis.json
"""

import argparse
import re
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from experiments.worldcist.adherence import adherence, plan_algorithm, plan_scaler
from experiments.worldcist.cross_replay import NO_LLM, read_rows, slug

FIELDS = ("scaler_ok", "drop_ok", "algo_ok")
MARGIN_S3 = 0.02
B = 5000


# ---------------------------------------------------------------- wczytanie

def load(out: Path, suite: Path, baseline: dict | None):
    plans = {tuple(r["key"]): r for r in read_rows(out / "plans.jsonl")}
    meta = {}
    for r in plans.values():
        ds = r["dataset"]
        if ds not in meta:
            cfg = yaml.safe_load((suite / ds / "config.yaml").read_text(encoding="utf-8"))
            df = pd.read_csv(suite / ds / cfg["dataset_path"])
            meta[ds] = (list(df.columns), cfg["target_column"])
            meta[ds + "#K"] = df[cfg["target_column"]].nunique()
    frames = {}
    for name in ("loops", "orders"):
        hold = {tuple(r["key"]): r for r in read_rows(out / f"holdout_{name}.jsonl")}
        rows = []
        for r in read_rows(out / f"{name}.jsonl"):
            planner, coder, ds, rep, draw = r["key"]
            h = hold.get(tuple(r["key"]), {})
            base = (baseline or {}).get(ds)
            has_code = bool(r.get("final_code"))
            # brak oceny albo błąd/timeout oceniacza to nie wynik modelu: wiersz wypada z miar holdoutu (liczba w raporcie)
            eval_missing = has_code and (not h or h.get("category") in ("evaluator", "timeout"))
            s2 = bool(h.get("holdout_ok")) and h.get("violation") is not True
            # H3 (protokół §1): przebieg bez ocenionego potoku albo z naruszeniem dostaje 1/K (stały predyktor),
            # żeby planista psujący przebiegi nie był oceniany tylko na tych, które przeżyły
            acc = None if eval_missing else (h.get("balanced_accuracy") if s2 else 1.0 / meta.get(ds + "#K", 2))
            rows.append({"planner": planner, "coder": coder, "dataset": ds, "base": ds.split("__")[0], "rep": rep, "draw": draw,
                         "plan_failed": bool(r.get("plan_failed")), "crash_role": r.get("role"),
                         "s0": float(bool(r.get("s0"))), "s1": float(bool(r.get("s1"))),
                         "iter_ok": np.sum(list(map(bool, (r.get("iter_s1") or {}).values()))) / max(1, r.get("iterations", 1)),
                         "attempts": r.get("attempts"), "seconds": r.get("seconds"),
                         "generator_code": r.get("generator_code"), "generator_empty": bool(r.get("generator_empty")),
                         "has_code": bool(r.get("final_code")), "evaluated": bool(h),
                         "holdout_category": h.get("category"), "violation": h.get("violation"),
                         "eval_missing": eval_missing, "s2": None if eval_missing else float(s2), "bal_acc": acc, "bal_acc_survivors": acc if s2 else None, "accuracy": h.get("accuracy") if h.get("holdout_ok") else None,
                         "delta_probe": None if acc is None or not base else acc - base["probe_holdout"]["balanced_accuracy"],
                         "s3": None if not base or eval_missing else float(s2 and acc >= base["probe_holdout"]["balanced_accuracy"] - MARGIN_S3),
                         "dup_only_iters": len(r.get("iter_dup_only") or []), "attempt": r.get("attempt", 0),
                         "key": tuple(r["key"])})
        frames[name] = pd.DataFrame(rows)
    if not frames["loops"].empty:          # holdout działającego kodu iteracji 0 (porównanie z kontrolami)
        h0 = {tuple(r["key"]): r for r in read_rows(out / "holdout_loops_it0.jsonl")}
        frames["loops"]["bal_acc_it0"] = [h0.get(k, {}).get("balanced_accuracy")
                                          if h0.get(k, {}).get("holdout_ok") and h0[k].get("violation") is not True else None
                                          for k in frames["loops"].key]
    return plans, meta, frames["loops"], frames["orders"]


def it0_vs_controls(loops: pd.DataFrame, orders: pd.DataFrame) -> dict:
    """Iteracja 0: plan modelu (holdout kodu iteracji 0 z pętli) wobec braku planu i planu z reguł, na wykonawcę.

    Obie strony na tych samych podziałach i tej samej regule: tylko przebiegi z ocenionym działającym kodem (bez imputacji),
    plus odsetek przebiegów, które taki kod mają (porażki zostają widoczne, a nie wliczone jako 1/K tylko z jednej strony)."""
    out = {}
    if "bal_acc_it0" not in loops or orders.empty:
        return out
    orders = orders[orders.dataset.isin(set(loops.dataset))]
    for c, g in loops.groupby("coder"):
        d = {"model_plan": {"mean": float(g.bal_acc_it0.mean()) if g.bal_acc_it0.notna().any() else None,
                            "share_with_code": float(g.bal_acc_it0.notna().mean()), "n": int(len(g))}}
        for p, h in orders[orders.coder == c].groupby("planner"):
            ok = h.bal_acc.where(h.s2 == 1)
            d[p] = {"mean": float(ok.mean()) if ok.notna().any() else None, "share_with_code": float(ok.notna().mean()),
                    "n": int(len(h))}
        out[c] = d
    return out


def plan_content_it0(loops: pd.DataFrame, orders: pd.DataFrame) -> dict:
    """Treść planu w iteracji 0, zanim wykonawca cokolwiek przeplanuje (najczystszy test treści planu; dodane 5.12,
    po danych, więc eksploracyjnie).

    (a) Między planami modeli: test planisty (ten sam co H1, rozstęp średnich) na S0, S1 i jakości działającego kodu
        iteracji 0, bez nieudanych planów, żeby mierzyć treść poprawnego planu, a nie porażkę planisty.
    (b) Plan modelu wobec kontroli (brak planu, plan z reguł): różnica na (zbiór bazowy, wykonawca), uśredniona
        w zbiorze bazowym; permutacja znaków po zbiorach (najmniejsze p = 2/64). Jakość tylko z działającego kodu,
        po obu stronach ta sama reguła (jak it0_vs_controls); osobno odsetek przebiegów z działającym kodem (S1)."""
    ok = loops[~loops.plan_failed]
    out = {"between_plans": {y: factor_test(ok, "planner", y) for y in ("s0", "s1", "bal_acc_it0")}}
    if orders.empty:
        return out
    orders = orders[orders.dataset.isin(set(loops.dataset))].assign(
        bal_acc_ok=lambda d: d.bal_acc.where(d.s2 == 1))
    model = {"s1": cells(ok, "s1").groupby(["base", "coder"]).s1.mean(),
             "bal_acc": cells(ok, "bal_acc_it0").groupby(["base", "coder"]).bal_acc_it0.mean()}
    for ctrl, g in orders.groupby("planner"):
        ctl = {"s1": cells(g, "s1").groupby(["base", "coder"]).s1.mean(),
               "bal_acc": cells(g, "bal_acc_ok").groupby(["base", "coder"]).bal_acc_ok.mean()}
        res = {}
        for y in ("s1", "bal_acc"):
            d = (model[y] - ctl[y]).dropna().groupby(level="base").mean()
            if len(d) < 2:
                res[y] = {"diff": None, "p": None}
                continue
            x = d.values
            signs = np.array(list(itertools.product([1, -1], repeat=len(x))))
            res[y] = {"diff": float(x.mean()), "p": float((np.abs((signs * x).mean(1)) >= abs(x.mean()) - 1e-12).mean()),
                      "bases_positive": int((x > 0).sum()), "bases": len(x)}
        out[f"model_minus_{ctrl}"] = res
    return out


def complete_datasets(df: pd.DataFrame) -> list[str]:
    """Zbiory__podziały z kompletem par planista x wykonawca; niepełne nie wchodzą do porównań."""
    if df.empty:
        return []
    want = set(itertools.product(sorted(df.planner.unique()), sorted(df.coder.unique())))
    return sorted(d for d, g in df.groupby("dataset") if set(zip(g.planner, g.coder)) == want)


# ---------------------------------------------------------------- testy

def cells(df: pd.DataFrame, y: str) -> pd.DataFrame:
    """Średnia po powtórkach w (para, zbiór-podział), potem po podziałach: każda para i każdy podział ważą tyle samo,
    także gdy runda 3 dała przekątnej drugą powtórkę."""
    d = df.dropna(subset=[y]).groupby(["base", "dataset", "planner", "coder"])[y].mean().reset_index()
    return d.groupby(["base", "planner", "coder"])[y].mean().reset_index()


def base_matrix(df: pd.DataFrame, factor: str, y: str) -> pd.DataFrame:
    """Wiersz = zbiór bazowy, kolumna = poziom czynnika; najpierw średnia w parze, żeby każda ważyła tyle samo."""
    cell = cells(df, y)
    return cell.groupby(["base", factor])[y].mean().unstack(factor)


def factor_test(df: pd.DataFrame, factor: str, y: str, seed: int = 0) -> dict:
    """Permutacja etykiet w obrębie całego zbioru bazowego; statystyka: rozstęp średnich poziomów."""
    M = base_matrix(df, factor, y).dropna()
    if len(M) < 2 or M.shape[1] < 2:
        return {"p": None, "bases": len(M)}
    v, rng = M.values, np.random.default_rng(seed)
    obs = np.ptp(v.mean(0))
    null = np.array([np.ptp(np.take_along_axis(v, np.argsort(rng.random(v.shape), 1), 1).mean(0)) for _ in range(B)])
    # rozstęp jest dodatnio obciążony (pod H0 też > 0), więc podajemy go obok rozkładu zerowego, nie z przedziałem
    return {"means": M.mean().round(4).to_dict(), "range": float(obs), "p": float(((null >= obs - 1e-12).sum() + 1) / (B + 1)),
            "null_mean": float(null.mean()), "null_p95": float(np.percentile(null, 95)), "bases": len(M)}


def decomposition(df: pd.DataFrame, y: str) -> dict:
    """Macierz 4x4 na zbiór bazowy: wariancja efektu głównego planisty, wykonawcy i reszty (interakcji).
    Porównanie ról tylko na tej samej zmiennej (protokół §4)."""
    out = {"planner": [], "coder": [], "residual": []}
    for _, g in df.groupby("base"):
        M = g.groupby(["planner", "coder"])[y].mean().unstack("coder")
        if M.isna().any().any() or min(M.shape) < 2:
            continue
        mu, r, c = M.values.mean(), M.values.mean(1) - M.values.mean(), M.values.mean(0) - M.values.mean()
        out["planner"].append(float(np.var(r)))
        out["coder"].append(float(np.var(c)))
        out["residual"].append(float(np.var(M.values - mu - r[:, None] - c[None, :])))
    return {k: (float(np.mean(v)) if v else None) for k, v in out.items()} | {"bases": len(out["planner"])}


def reasoning_contrast(df: pd.DataFrame, y: str, think: str, plain: str) -> dict:
    """Ta sama konfiguracja wag z myśleniem i bez: różnica w roli planisty (przy tym samym wykonawcy) i w roli
    wykonawcy (przy tym samym planiście), uśredniona w zbiorze bazowym; test: permutacja znaków po zbiorach."""
    c = cells(df, y)
    out = {}
    for role, other in (("planner", "coder"), ("coder", "planner")):
        t = c[c[role] == think].set_index(["base", other])[y]
        p = c[c[role] == plain].set_index(["base", other])[y]
        d = (t - p).dropna().groupby(level="base").mean()
        if len(d) < 2:
            out[role] = {"diff": None, "p": None}
            continue
        x = d.values
        signs = np.array(list(itertools.product([1, -1], repeat=len(x))))
        out[role] = {"diff": float(x.mean()), "p": float((np.abs((signs * x).mean(1)) >= abs(x.mean()) - 1e-12).mean()),
                     "bases_positive": int((x > 0).sum()), "bases": len(x)}
    return out


def mixing_test(df: pd.DataFrame, y: str) -> dict:
    """Mieszane wobec jednego modelu: różnica (średnia poza przekątną minus przekątna) na zbiór bazowy."""
    c = cells(df, y)
    d = c.assign(mixed=c.planner != c.coder).groupby(["base", "mixed"])[y].mean().unstack("mixed")
    if True not in d.columns or False not in d.columns:
        return {"diff": None, "p": None}
    d = d.dropna()
    if len(d) < 2:
        return {"diff": None, "p": None}
    x = (d[True] - d[False]).values
    signs = np.array(list(itertools.product([1, -1], repeat=len(x))))
    perm = np.abs((signs * x).mean(1))
    return {"mixed": float(d[True].mean()), "single": float(d[False].mean()), "diff": float(x.mean()),
            "p": float((perm >= abs(x.mean()) - 1e-12).mean()), "bases_positive": int((x > 0).sum()), "bases": len(x)}


def cluster_ci(df: pd.DataFrame, y: str, seed: int = 0) -> list[float] | None:
    """Bootstrap zbiorów bazowych (6 klastrów, więc przedział jest orientacyjny); średnie z komórek par."""
    g = cells(df, y).groupby("base")[y].mean().values
    if len(g) < 3:
        return None
    rng = np.random.default_rng(seed)
    m = g[rng.integers(0, len(g), (B, len(g)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def level_ci(df: pd.DataFrame, factor: str, y: str, seed: int = 0) -> dict:
    """Średnia poziomu czynnika (po komórkach par) z bootstrapem zbiorów bazowych; orientacyjnie (6 klastrów)."""
    M = base_matrix(df, factor, y)
    rng, out = np.random.default_rng(seed), {}
    idx = rng.integers(0, len(M), (B, len(M)))
    for lev in M.columns:
        v = M[lev].values
        if np.isnan(v).any() or len(v) < 3:
            continue
        m = v[idx].mean(1)
        out[lev] = {"mean": float(v.mean()), "ci": [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]}
    return out


def _unused_range_ci(df: pd.DataFrame, factor: str, y: str, seed: int = 0) -> list[float] | None:
    """Przedział bootstrapowy (zbiory bazowe) dla rozstępu średnich poziomów czynnika."""
    M = base_matrix(df, factor, y).dropna()
    if len(M) < 3:
        return None
    rng = np.random.default_rng(seed)
    r = [np.ptp(M.values[rng.integers(0, len(M), len(M))].mean(0)) for _ in range(B)]
    return [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]


def holm(ps: dict) -> dict:
    items, out, run = sorted((p, k) for k, p in ps.items() if p is not None), {}, 0.0
    for i, (p, k) in enumerate(items):
        run = max(run, min(1.0, p * (len(items) - i)))
        out[k] = run
    return out


# ---------------------------------------------------------------- zgodność z planem

def adherence_cells(df: pd.DataFrame, plans: dict, meta: dict):
    """Dla każdego (zbiór, powtórka, wykonawca, pole): macierz M[i, j] = kod napisany z planu i spełnia plan j."""
    cells = []
    planners = sorted(p for p in df.planner.unique() if p not in NO_LLM)
    for (ds, rep, draw, coder), g in df[df.planner.isin(planners)].groupby(["dataset", "rep", "draw", "coder"]):
        g = g.set_index("planner")
        have = [p for p in planners if p in g.index and plans.get((p, ds, rep), {}).get("ok")]
        if len(have) < 2:
            continue
        cols, target = meta[ds]
        for f in FIELDS:
            M = np.full((len(have), len(have)), np.nan)
            req = [requirement(plans[(q, ds, rep)], f, cols, target) for q in have]
            for i, pi in enumerate(have):
                for j, pj in enumerate(have):
                    pl = plans[(pj, ds, rep)]
                    v = adherence(pl["plan"], g.loc[pi, "generator_code"], cols, pl.get("algorithms") or [], target)[f]
                    M[i, j] = np.nan if v is None else float(v)
            cells.append({"dataset": ds, "base": ds.split("__")[0], "coder": coder, "rep": rep, "draw": draw,
                          "field": f, "planners": have, "M": M, "req": req})
    return cells


def requirement(plan_row: dict, field: str, cols, target):
    """Mierzalna treść planu w danym polu; None, gdy plan jej nie określa."""
    p, algos = plan_row["plan"], plan_row.get("algorithms") or []
    if field == "scaler_ok":
        return plan_scaler(p.get("scaling_method"))
    if field == "algo_ok":
        return plan_algorithm(algos[0]) if algos else None
    raw = p.get("features_to_drop")
    drop = tuple(sorted(c for c in raw if isinstance(c, str) and c in cols and c != target)) if isinstance(raw, list) else ()
    return drop or None


def lift(cell: dict, pi=None) -> tuple[float, float, int]:
    """(suma trafień dostanego planu, suma oczekiwanych z przypadku, liczba kodów informatywnych).

    Informatywność wynika z PLANÓW, nie z wyniku: w tym zbiorze plany muszą się różnić w danym polu. Kod, który nie
    spełnia żadnego planu, zostaje (trafień 0), bo to też jest niezrealizowany plan."""
    M, req = cell["M"], cell["req"]
    own = exp = 0.0
    n = 0
    if len({r for r in req if r is not None}) < 2:
        return 0.0, 0.0, 0
    pi = np.arange(len(M)) if pi is None else pi
    for i in range(len(M)):
        row = M[i]
        if np.isnan(row[pi[i]]):
            continue
        own += row[pi[i]]
        exp += np.nanmean(row)
        n += 1
    return own, exp, n


def adherence_summary(cells: list[dict], seed: int = 0) -> dict:
    """Patrz niżej; permutacja przydziału planów jest JEDNA na (zbiór-podział, powtórka, wykonawca), wspólna dla pól."""
    return _adherence_summary(cells, seed)


def _adherence_summary(cells: list[dict], seed: int = 0) -> dict:
    """Ile własnego planu realizuje kod ponad to, co wynika z przypadku.

    own: odsetek trafień własnego planu; chance: średnie trafienie wszystkich planów tego zbioru przez ten sam kod.
    Test: w obrębie (zbiór, wykonawca, pole) przestawiamy plany między kodami (H0: kod nie zależy od dostanego planu)."""
    out, rng = {}, np.random.default_rng(seed)
    for name, sel in [("all", cells)] + [(f, [c for c in cells if c["field"] == f]) for f in FIELDS]:
        tot = np.array([lift(c) for c in sel], dtype=float).reshape(-1, 3)
        n = int(tot[:, 2].sum()) if len(tot) else 0
        if not n:
            out[name] = {"n": 0}
            continue
        obs = (tot[:, 0].sum() - tot[:, 1].sum()) / n
        raw = [c["M"][i, i] for c in sel for i in range(len(c["M"])) if not np.isnan(c["M"][i, i])]
        cnt = 0
        groups = sorted({(c["dataset"], c.get("rep", 0), c.get("draw", 0), c["coder"]) for c in sel})
        for _ in range(B // 5):
            perm = {g: None for g in groups}
            s, n_perm = 0.0, 0
            for c in sel:
                g = (c["dataset"], c.get("rep", 0), c.get("draw", 0), c["coder"])
                if perm[g] is None:
                    perm[g] = rng.permutation(len(c["M"]))
                o, e, k = lift(c, perm[g])
                s, n_perm = s + o - e, n_perm + k
            cnt += s / max(1, n_perm) >= obs - 1e-12    # liczba składników zależy od permutacji (puste pola)
        by = {}
        for c in sel:
            o, e, k = lift(c)
            by.setdefault(c["coder"], []).append((o, e, k))
        out[name] = {"raw_rate": float(np.mean(raw)), "n_raw": len(raw), "n": n, "own": tot[:, 0].sum() / n,
                     "chance": tot[:, 1].sum() / n, "lift": obs, "p": (cnt + 1) / (B // 5 + 1),
                     "lift_by_coder": {k: (sum(x[0] for x in v) - sum(x[1] for x in v)) / max(1, sum(x[2] for x in v))
                                       for k, v in by.items()},
                     "n_by_coder": {k: int(sum(x[2] for x in v)) for k, v in by.items()}}
    return out


def adherence_self_vs_foreign(cells: list[dict]) -> dict:
    """Odsetek spełnionych pól dostanego planu, osobno gdy planista = wykonawca (własny plan) i gdy inny model
    (eksploracyjnie; wszystkie przypadki z wymaganiem w polu, nie tylko informatywne)."""
    out = defaultdict(list)
    for c in cells:
        coder = c["coder"].replace(":", "_").replace("-", "_").replace("+", "_")
        for i, p in enumerate(c["planners"]):
            v = c["M"][i, i]
            if not np.isnan(v) and c["req"][i] is not None:
                k = "self" if p.replace("-", "_") == coder else "foreign"
                out[(c["field"], k)].append(float(v))
                out[("all", k)].append(float(v))
    return {f"{f}|{k}": {"rate": float(np.mean(v)), "n": len(v)} for (f, k), v in sorted(out.items())}


def no_plan_prior(orders: pd.DataFrame, plans: dict, meta: dict) -> dict:
    """Jak często kod BEZ planu spełnia plan modelu (prior wykonawcy): punkt odniesienia dla zgodności."""
    out = defaultdict(list)
    if orders.empty:
        return {}
    for _, r in orders[orders.planner == "none"].iterrows():
        cols, target = meta[r.dataset]
        for (p, ds, rep), pl in plans.items():
            if ds == r.dataset and p not in NO_LLM and pl.get("ok"):
                a = adherence(pl["plan"], r.generator_code, cols, pl.get("algorithms") or [], target)
                for f in FIELDS:
                    if a[f] is not None:
                        out[(r.coder, f)].append(float(a[f]))
    return {f"{c}|{f}": {"rate": float(np.mean(v)), "n": len(v)} for (c, f), v in out.items()}


# ---------------------------------------------------------------- porażki (eksploracyjnie, protokół §9 w. 4)

FAILURE_CATEGORIES = [("no_code", r"No generated code"), ("leakage_static", r"WYCIEK"),
                      ("section_markers", r"znacznik|brakuje sekcji|brak sekcji"), ("undefined_names", r"nieistniej"),
                      ("smoke_run", r"PRÓBNE URUCHOMIENIE"), ("timeout", r"timed out|imeout"), ("syntax", r"SyntaxError")]


FAILURE_GROUP = {"no_code": "contract", "section_markers": "contract", "leakage_static": "harness_rule",
                 "smoke_run": "execution", "undefined_names": "execution", "syntax": "execution", "timeout": "execution",
                 "other": "execution"}


def failure_category(e: dict) -> str:
    st = str(e.get("status"))
    if st == "success":
        return "ok"
    if st.startswith("duplicate"):
        return "duplicate"
    m = str(e.get("error", ""))
    return next((k for k, rx in FAILURE_CATEGORIES if re.search(rx, m)), "other")


def failure_taxonomy(out: Path, datasets) -> dict:
    """Na wykonawcę: rozkład wyników prób wykonania (ważony liczbą prób) i odsetek iteracji, w których porażkę 1. próby
    naprawił debugger (późniejsza próba z wynikiem; duplikat nie jest naprawą). Tylko podane zbiory-podziały."""
    res, datasets = {}, set(datasets)
    rows = [r for r in read_rows(out / "loops.jsonl") if r["dataset"] in datasets]
    for coder in sorted({r["coder"] for r in rows}):
        cnt, fail, fixed = defaultdict(int), 0, 0
        for r in (r for r in rows if r["coder"] == coder):
            per_it = defaultdict(list)
            for e in r.get("executions") or []:
                c = failure_category(e)
                cnt[c] += 1
                per_it[e.get("iteration")].append(c == "ok")
            for v in per_it.values():
                if v and not v[0]:
                    fail += 1
                    fixed += any(v[1:])
        tot = sum(cnt.values())
        groups = defaultdict(int)
        for k, n in cnt.items():
            groups[FAILURE_GROUP.get(k, k)] += n
        res[coder] = {"attempts": tot, "shares": {k: n / tot for k, n in sorted(cnt.items())} if tot else {},
                      "group_shares": {k: n / tot for k, n in sorted(groups.items())} if tot else {},
                      "iterations_failed_first": fail, "repaired": fixed, "repair_rate": fixed / fail if fail else None}
    return res


# ---------------------------------------------------------------- koszt i role

def events_summary(out: Path) -> dict:
    """Wywołania na rolę i model; tylko z prób zapisanych jako wynik (bez ponowień po awarii i unieważnionych serii)."""
    valid = {}
    for name in ("plans", "loops", "orders"):
        for r in read_rows(out / f"{name}.jsonl"):
            valid[tuple(r["key"])] = r.get("attempt", 0)
    by = defaultdict(lambda: defaultdict(float))
    path = out / "events.jsonl"
    for line in path.open(encoding="utf-8") if path.exists() else []:
        try:
            e = json.loads(line)
        except ValueError:
            continue
        k = tuple(e.get("key") or ())
        if k not in valid or e.get("attempt", 0) != valid[k]:
            continue
        m = slug(e["model"] + ("+think" if e.get("reasoning") not in (None, "", "none") else ""))   # jak w kluczach
        for k in [(m, e["role"]), (m, "ALL")]:
            d = by[k]
            d["calls"] += 1
            d["errors"] += not e["ok"]
            d["empty"] += bool(e.get("empty"))
            d["truncated"] += e.get("finish_reason") == "length"
            d["input_tokens"] += e.get("input_tokens") or 0
            d["output_tokens"] += e.get("output_tokens") or 0
            d["seconds"] += e.get("seconds") or 0
    return {f"{m}|{r}": dict(d) for (m, r), d in by.items()}


# ---------------------------------------------------------------- całość

def pair_table(df: pd.DataFrame, cols) -> dict:
    out = {}
    for (p, c), g in df.groupby(["planner", "coder"]):
        out[f"{p}|{c}"] = {"runs": len(g), **{k: (float(g[k].astype(float).mean()) if g[k].notna().any() else None) for k in cols}}
    return out


def analyze(plans, meta, loops, orders, events) -> dict:
    res = {"counts": {"plans": len(plans), "plans_ok": int(sum(p["ok"] for p in plans.values())),
                      "loops": len(loops), "orders": len(orders)},
           "plan_failures": {f"{p}|{r['role']}": None for (p, _, _), r in plans.items() if not r["ok"]},
           "events": events}
    fails = defaultdict(int)
    for (p, _, _), r in plans.items():
        if not r["ok"]:
            fails[f"{p}|{r['role']}"] += 1
    res["plan_failures"] = dict(fails)
    if not loops.empty:
        keep = complete_datasets(loops)
        full = loops[loops.dataset.isin(keep)]
        res["complete_datasets"], res["dropped_datasets"] = keep, sorted(set(loops.dataset) - set(keep))
        cols = ("s0", "s1", "iter_ok", "s2", "s3", "bal_acc", "delta_probe", "seconds")
        res["pairs"] = pair_table(full, cols)
        res["factors"] = {y: {f: factor_test(full, f, y) for f in ("planner", "coder")}
                          for y in ("s0", "iter_ok", "s2", "bal_acc", "delta_probe")}
        res["factors_excluding_plan_failures"] = {y: {f: factor_test(full[~full.plan_failed], f, y) for f in ("planner", "coder")}
                                                  for y in ("s0", "iter_ok")}
        res["mixing"] = {y: mixing_test(full, y) for y in ("iter_ok", "s2", "delta_probe")}
        res["decomposition"] = {y: decomposition(full, y) for y in ("s0", "iter_ok", "bal_acc")}
        names = set(full.planner) | set(full.coder)
        res["reasoning"] = {pair: {y: reasoning_contrast(full, y, *pair.split("|")) for y in ("s0", "iter_ok", "bal_acc")}
                            for pair in sorted(f"{n}|{n[:-len('_think')]}" for n in names
                                               if n.endswith("_think") and n[:-len("_think")] in names)}
        res["h3_survivors_only"] = {f: factor_test(full.dropna(subset=["bal_acc_survivors"]), f, "bal_acc_survivors")
                                    for f in ("planner", "coder")}
        res["ci"] = {y: cluster_ci(full, y) for y in ("s0", "iter_ok", "s2", "delta_probe")}
        res["coder_ci"] = {y: level_ci(full, "coder", y) for y in ("s0", "iter_ok")}
        res["counts_complete"] = {"loops": int(len(full)), "datasets": len(keep),
                                  "model_plans": int(sum(1 for (p, d, _), r in plans.items() if d in keep and p not in NO_LLM)),
                                  "model_plans_ok": int(sum(r["ok"] for (p, d, _), r in plans.items() if d in keep and p not in NO_LLM)),
                                  "orders": int(orders.dataset.isin(keep).sum()) if not orders.empty else 0}
        res["eval_missing"] = int(full.eval_missing.sum())
        res["generator_empty"] = int(full.generator_empty.sum())
        res["dup_only_iterations"] = int(full.dup_only_iters.sum())
        qwen = full[full.planner.str.startswith("qwen") & full.coder.str.startswith("qwen") & (full.planner != full.coder)]
        res["qwen_family_pairs"] = pair_table(qwen, ("s0", "iter_ok", "bal_acc"))
        ok_runs = full[full.s2 == 1]
        res["cost_per_successful_pipeline"] = {c: {"seconds": float(g.seconds.sum() / max(1, (g.s2 == 1).sum()))}
                                               for c, g in full.groupby("coder")}
        res["it0_vs_controls"] = it0_vs_controls(full, orders)
        res["plan_content_it0"] = plan_content_it0(full, orders)
        res["holdout_categories"] = full.holdout_category.fillna("bez kodu").value_counts().to_dict()
        res["violations"] = {"true": int((full.violation == True).sum()), "undetermined": int((full.has_code & full.evaluated & full.holdout_category.eq("ok") & full.violation.isna()).sum())}  # noqa: E712
        res["crashes"] = full.crash_role.dropna().value_counts().to_dict()
        acells = adherence_cells(full, plans, meta)
        res["adherence"] = adherence_summary(acells)
        res["adherence_self_vs_foreign"] = adherence_self_vs_foreign(acells)
        primary = {"H1 wykonawca -> S0": res["factors"]["s0"]["coder"].get("p"),
                   "H2 kod realizuje dostany plan": res["adherence"].get("all", {}).get("p")}
        # H3 bez mocy (power_5x5.txt: 0,12 przy 1 podziale, 0,17 przy 2, rozstęp 4 pp) -> opis: rozstęp średnich planistów z przedziałem
        res["h3_planner_quality"] = {"test": res["factors"]["bal_acc"]["planner"],
                                     "survivors_only": res["h3_survivors_only"]["planner"],
                                     "excluding_plan_failures": factor_test(full[~full.plan_failed], "planner", "bal_acc")}
        res["primary"] = {"p": primary, "holm": holm(primary)}
    if not orders.empty:
        res["controls"] = pair_table(orders, ("s0", "s1", "s2", "s3", "bal_acc", "delta_probe"))
        res["no_plan_prior"] = no_plan_prior(orders, plans, meta)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    for a in ("--suite", "--out", "--json"):
        ap.add_argument(a, type=Path, required=True)
    ap.add_argument("--baseline", type=Path)
    args = ap.parse_args()
    baseline = json.loads(args.baseline.read_text(encoding="utf-8")) if args.baseline else None
    plans, meta, loops, orders = load(args.out, args.suite, baseline)
    res = analyze(plans, meta, loops, orders, events_summary(args.out))
    res["failures"] = failure_taxonomy(args.out, res.get("complete_datasets", []))
    args.json.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print("zapisano", args.json, "| komplet zbiorów:", res.get("complete_datasets"), "| główne:", res.get("primary"))


if __name__ == "__main__":
    main()
