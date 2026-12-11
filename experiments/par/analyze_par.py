"""Analiza artykułu PAR według par_automation/protokol_v2.md (zamrożony 6.12.2026).

Dwa etapy:
  extract  przechodzi po katalogach przebiegów (out/loops.jsonl + out/loops/...) i zapisuje:
           rounds.jsonl: jedna runda 1–7 z zamówioną akcją: D (detektor AST, zamrożony), kategorie, miara I;
           runs.jsonl:   jeden przebieg: iter_ok₁₋₇, wynik, rundy działające, trajektoria, tokeny, decyzje ENF.
  stats    liczy rodzinę A (E1 (i), E3), opisy E2, E4–E6, rodzinę B (P2–P4, Holm) i opisy A3, R1 na plikach z extract.

Pomiar rundy jak przy walidacji detektora: ostatnia rewizja iteracji w compliance_log.jsonl wobec zapisanego pliku
lidera (`leader_iteration`, ostatnia rewizja), oba po podmianie protokołu.
"""
import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from mlagents.control.action_detector import detect_actions
from mlagents.control.compliance_log import saved_code
from mlagents.control.enf import is_clean_narrow
from mlagents.control.strategy_contract import STRATEGY_SECTION

SEED = 20261206
NPERM = 10_000
SECTION_RE = re.compile(r"=== ([A-Z_]+)_START ===(.*?)=== \1_END ===", re.S)
# sekcje przypisane skutkom z A(a): przy zmianie algorytmu dozwolone balansowanie żyje w HYPERPARAMETERS
A_SECTIONS = {"ALGORITHM_SELECTION": {"HYPERPARAMETERS"}}


# ------------------------------------------------------------------------------------------------ extract

def _sections(code: str) -> dict:
    return {m.group(1): "\n".join(l.strip() for l in m.group(2).strip().splitlines() if l.strip()
                                  and not l.strip().startswith("#"))
            for m in SECTION_RE.finditer(code or "")}


def measure_i(requested: str, leader: str, new: str) -> tuple[int, int]:
    """Miara I (protokół §3.1): zmienione sekcje i linie poza sekcją akcji, bez IMPORTS i sekcji z A(a)."""
    sl, sn = _sections(leader), _sections(new)
    skip = {"IMPORTS", STRATEGY_SECTION.get(requested, "")} | A_SECTIONS.get(requested, set())
    sek = lin = 0
    for name in (set(sl) | set(sn)) - skip:
        a, b = sl.get(name, "").splitlines(), sn.get(name, "").splitlines()
        if a != b:
            sek += 1
            lin += len(set(a) ^ set(b))
    return sek, lin


def _run_dir(out: Path, key: list) -> Path:
    planner, coder, dataset, rep, draw = key
    return out / "loops" / planner / coder / f"r{rep}_d{draw}" / dataset


def extract_run(row: dict, run_dir: Path, tag: str) -> tuple[dict, list]:
    key = row["key"]
    comp = []
    cpath = run_dir / "compliance_log.jsonl"
    if cpath.exists():
        comp = [json.loads(l) for l in cpath.open(encoding="utf-8")]
    executed = set()                          # (iteracja, rewizja) kodu, który został wykonany
    tpath = run_dir / "trial_log.jsonl"
    if tpath.exists():
        executed = {(t.get("iteration"), t.get("revision")) for t in map(json.loads, tpath.open(encoding="utf-8"))}
    last, reqs = {}, {}
    for r in comp:
        if r.get("iteration", 0) >= 1:
            reqs[r["iteration"]] = r
            if (r["iteration"], r.get("revision")) in executed:
                last[r["iteration"]] = r      # ostatni WYKONANY kod iteracji (§3.1); duplikaty i odrzucone bez wykonania pomijamy
    no_exec = sum(1 for it, r in reqs.items() if it not in last and r.get("requested"))
    enf_by_it = defaultdict(list)
    for e in row.get("enf") or []:
        enf_by_it[e.get("iteration")].append(e)
    rounds = []
    no_leader = missing = 0
    for it, r in sorted(last.items()):
        req = r.get("requested")
        if not req:
            continue
        if r.get("leader_iteration") is None:     # iteracja 0 bez działającego kodu: brak odniesienia dla D
            no_leader += 1
            continue
        leader = saved_code(run_dir, r["leader_iteration"])
        new_p = run_dir / f"code_{it}_{r['revision']}.py"
        if leader is None or not new_p.exists():
            missing += 1
            continue
        new = new_p.read_text(encoding="utf-8")
        d = detect_actions(leader, new)
        sek, lin = measure_i(req, leader, new)
        rounds.append({"tag": tag, "key": key, "coder": key[1], "dataset": key[2], "draw": key[4], "it": it,
                       "rev": r["revision"], "requested": req, "leader_it": r["leader_iteration"],
                       "D": sorted(d) if d is not None else None,
                       "executed": (req in d) if d is not None else None,
                       "clean_strict": (d == {req}) if d is not None else None,
                       "clean_narrow": is_clean_narrow(req, d),
                       "duplicate": bool(r.get("duplicate")), "I_sek": sek, "I_lin": lin,
                       **enf_round(req, enf_by_it.get(it, []))})
    it_s1 = row.get("iter_s1") or {}
    done = int(row.get("iterations_done") or 0)
    traj = defaultdict(list)
    for it, acc in row.get("trajectory") or []:
        if it is not None and acc is not None and 1 <= it <= 7:
            traj[it].append(acc)
    enf = row.get("enf") or []
    run = {"tag": tag, "key": key, "coder": key[1], "dataset": key[2], "draw": key[4],
           "plan_failed": bool(row.get("plan_failed")), "iterations_done": done,
           "working": {k: bool(it_s1.get(str(k))) for k in range(1, 8)},
           "dup_only": sorted(row.get("iter_dup_only") or []),
           "iter_ok17": sum(bool(it_s1.get(str(k))) for k in range(1, 8)) / 7,
           "acc_by_round": {k: v[-1] for k, v in traj.items()},
           "cv_accuracy": row.get("cv_accuracy"), "attempt": row.get("attempt", 0),
           "enf_rejections": sum(1 for e in enf if e.get("rejected")),
           "enf_forced_exec": sum(1 for e in enf if e.get("accepted") is False and not e.get("rejected")),
           "enf_decisions": len(enf),
           "enf_gen_entries": sum(1 for e in enf if e.get("source") != "debugger"),
           "enf_gen_decided": sum(1 for e in enf if e.get("source") != "debugger" and e.get("accepted") is not None), "s0": bool(row.get("s0")), "s1": bool(row.get("s1")),
           "rounds_no_leader": no_leader, "rounds_missing_file": missing, "rounds_no_exec": no_exec,
           "exec_statuses": Counter(e.get("status") for e in row.get("executions") or [] if (e.get("iteration") or 0) >= 1),
           "code0_sha": hashlib.sha256((saved_code(run_dir, 0) or "").encode()).hexdigest()[:16],
           "req1": last.get(1, {}).get("requested"),
           "dir_sha256": _dir_sha(run_dir)}
    return run, rounds


def enf_round(req: str, es: list) -> dict:
    """Przepływ rundy w ENF (§3.1: także pierwszy zaakceptowany kod). Puste w kontroli."""
    if not es:
        return {}
    es = sorted(es, key=lambda e: e.get("revision", 0))
    gen = [e for e in es if e.get("source") != "debugger"]
    first_ok = next((e for e in gen if e.get("accepted") is True), None)
    decisive = next((e for e in gen if e.get("accepted") is True or e.get("rejected") is False), None)
    if not gen:
        out = "brak_decyzji_generatora"
    elif first_ok is not None and first_ok is decisive:
        out = f"przyjety_po_{gen.index(first_ok)}_odrzuceniach"
    elif decisive is not None and decisive.get("accepted") is False:
        out = "wykonany_mimo_odrzucen"
    elif decisive is not None and decisive.get("accepted") is None:
        out = "bez_rozstrzygniecia_D_None"
    else:
        out = "inne"
    dbg = decisive is not None and any(e.get("source") == "debugger" and e.get("revision", 0) > decisive.get("revision", 0)
                                       for e in es)
    return {"enf_outcome": out, "enf_debugger_after": dbg, "enf_n_gen": len(gen),
            "enf_first_ok_clean_narrow": is_clean_narrow(req, set(first_ok["D"])) if first_ok and first_ok.get("D") is not None else None}


def _dir_sha(d: Path) -> str:
    h = hashlib.sha256()
    for f in sorted(p for p in d.rglob("*") if p.is_file()):
        h.update(str(f.relative_to(d)).encode()); h.update(hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()


def tokens_by_key(out: Path) -> dict:
    tok = defaultdict(lambda: defaultdict(lambda: [0, 0, 0]))
    p = out / "events.jsonl"
    if not p.exists():
        return {}
    for l in p.open(encoding="utf-8"):
        e = json.loads(l)
        if e.get("stage") != "loop" or not e.get("key"):
            continue
        t = tok[tuple(e["key"])][e.get("attempt", 0)]
        t[0] += e.get("input_tokens") or 0
        t[1] += e.get("output_tokens") or 0
        t[2] += 1
    return tok


def cmd_extract(args) -> None:
    out_runs, out_rounds = [], []
    hashes = {}
    for spec in args.source:
        tag, out, code_root = (spec.split(":") + [None])[:3]
        out = Path(out)
        code_roots = [Path(c) for c in (code_root or str(out)).split(",")]
        lp = out / "loops.jsonl"
        for name in ("loops.jsonl", "events.jsonl", "models.jsonl"):
            if (out / name).exists():
                hashes[str(out / name)] = hashlib.sha256((out / name).read_bytes()).hexdigest()
        tok = tokens_by_key(out)
        rows = [json.loads(l) for l in lp.open(encoding="utf-8")]
        if args.draws:
            rows = [r for r in rows if r["key"][4] in args.draws]
        for row in rows:
            if row.get("plan_failed"):
                out_runs.append({"tag": tag, "key": row["key"], "coder": row["key"][1], "dataset": row["key"][2],
                                 "draw": row["key"][4], "plan_failed": True})
                continue
            rd = next((_run_dir(c, row["key"]) for c in code_roots if _run_dir(c, row["key"]).exists()), None)
            if rd is None:
                print("brak katalogu", tag, row["key"])
                continue
            run, rounds = extract_run(row, rd, tag)
            t = tok.get(tuple(row["key"]), {}).get(row.get("attempt", 0))
            run["tokens_in"], run["tokens_out"], run["llm_calls"] = (t if t else (None, None, None))
            out_runs.append(run)
            out_rounds.extend(rounds)
    od = Path(args.out)
    od.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()          # skrót katalogów przebiegów (compliance_log, kod, logi) w kolejności zapisu
    for r in out_runs:
        h.update((r.get("dir_sha256") or "").encode())
    hashes["katalogi_przebiegow"] = h.hexdigest()
    with open(od / "runs.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in out_runs)
    with open(od / "rounds.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in out_rounds)
    (od / "inputs_sha256.json").write_text(json.dumps(hashes, indent=1), encoding="utf-8")
    print(f"przebiegi {len(out_runs)}, rundy {len(out_rounds)}")


# ------------------------------------------------------------------------------------------------ statystyka

def signflip(x, rng, nperm=NPERM) -> float:
    """Test zmiany znaków średniej, jednostronny (H1: średnia > 0)."""
    x = np.asarray(x, float)
    obs = x.mean()
    s = rng.choice([-1.0, 1.0], size=(nperm, len(x)))
    return float((1 + np.sum((s * x).mean(1) >= obs - 1e-12)) / (nperm + 1))


def t_ci(x, level=0.95, one_sided=False):
    from scipy import stats
    x = np.asarray(x, float)
    n = len(x)
    se = x.std(ddof=1) / math.sqrt(n)
    q = stats.t.ppf(level if one_sided else (1 + level) / 2, n - 1)
    return (float(x.mean() - q * se), None) if one_sided else (float(x.mean() - q * se), float(x.mean() + q * se))


def dataset_sensitivity(values: dict) -> dict:
    """Wrażliwość na poziomie zbiorów: średnie zbiorów, przedział t (5 st. swobody), dokładny test znaków."""
    m = np.array([np.mean(v) for v in values.values()])
    pats = np.array([[1 if (i >> j) & 1 else -1 for j in range(len(m))] for i in range(2 ** len(m))])
    p = float(np.mean((pats * m).mean(1) >= m.mean() - 1e-12))
    lo, hi = t_ci(m) if len(m) > 1 else (None, None)
    return {"n_zbiorow": len(m), "srednia": float(m.mean()), "t95": [lo, hi], "p_zmiana_znakow_srednich_dokladny": p,
            "srednie": {k: float(np.mean(v)) for k, v in values.items()}}


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [c - h, c + h]


def _load(d: Path, name: str):
    return [json.loads(l) for l in (d / name).open(encoding="utf-8")]


def family_a(runs, rounds, rng) -> dict:
    """E1 (i), E3 i opisy E2, E4, E5 dla par (ENF = tag 'on', kontrola = 'off')."""
    pk = lambda r: (r["coder"], r["dataset"], r["draw"])
    R = {(r["tag"], pk(r)): r for r in runs if not r.get("plan_failed")}
    rd = defaultdict(list)
    for x in rounds:
        rd[(x["tag"], (x["coder"], x["dataset"], x["draw"]))].append(x)
    pairs = sorted({k for t, k in R if t == "on"} & {k for t, k in R if t == "off"})
    res = {"pary": len(pairs)}
    for wersja in ("clean_narrow", "clean_strict", "executed"):
        d, ds, wyl = [], defaultdict(list), 0
        per = defaultdict(list)
        for k in pairs:
            a = [x[wersja] for x in rd[("on", k)] if x["D"] is not None]
            b = [x[wersja] for x in rd[("off", k)] if x["D"] is not None]
            if not a or not b:
                wyl += 1
                continue
            v = np.mean(a) - np.mean(b)
            d.append(v); ds[k[1]].append(v); per[k[0]].append(v)
        res[f"E1_{wersja}"] = {"n_par": len(d), "wylaczone_pary": wyl, "srednia_roznica": float(np.mean(d)),
                               "t95": t_ci(d), "dolna_t95_jednostronna": t_ci(d, one_sided=True)[0],
                               "p_signflip": signflip(d, rng),
                               "wg_wykonawcy": {c: {"n": len(v), "srednia": float(np.mean(v))} for c, v in per.items()},
                               "zbiory": dataset_sensitivity(ds)}
    for tag in ("on", "off"):
        xs = [x for k in pairs for x in rd[(tag, k)]]
        res[f"rundy_{tag}"] = {"n": len(xs), "D_None": sum(x["D"] is None for x in xs),
                               **{w: float(np.mean([x[w] for x in xs if x["D"] is not None]))
                                  for w in ("executed", "clean_strict", "clean_narrow")},
                               "I_sek": float(np.mean([x["I_sek"] for x in xs])),
                               "I_lin": float(np.mean([x["I_lin"] for x in xs]))}
    # miara I: średnia par (ENF − kontrola), wspierająca
    di = [np.mean([x["I_sek"] for x in rd[("on", k)]] or [0]) - np.mean([x["I_sek"] for x in rd[("off", k)]] or [0])
          for k in pairs]
    res["I_sek_roznica_par"] = {"srednia": float(np.mean(di)), "t95": t_ci(di)}
    # E3
    d = [R[("on", k)]["iter_ok17"] - R[("off", k)]["iter_ok17"] for k in pairs]
    ds, per = defaultdict(list), defaultdict(list)
    for k, v in zip(pairs, d):
        ds[k[1]].append(v + 0.10); per[k[0]].append(v)
    res["E3"] = {"srednia_roznica": float(np.mean(d)), "t95": t_ci(d), "dolna_t95_jednostronna": t_ci(d, one_sided=True)[0],
                 "p_signflip_margines_0.10": signflip(np.array(d) + 0.10, rng),
                 "wg_wykonawcy": {c: {"n": len(v), "srednia": float(np.mean(v)), "t95": t_ci(v)} for c, v in per.items()},
                 "zbiory_z_marginesem": dataset_sensitivity(ds),
                 "iter_ok17_on": float(np.mean([R[("on", k)]["iter_ok17"] for k in pairs])),
                 "iter_ok17_off": float(np.mean([R[("off", k)]["iter_ok17"] for k in pairs]))}
    def ok_bez_dup(r):
        ks = [k for k in range(1, 8) if k not in set(r["dup_only"])]
        return sum(r["working"][k] for k in ks) / len(ks) if ks else 0.0
    d2 = [ok_bez_dup(R[("on", k)]) - ok_bez_dup(R[("off", k)]) for k in pairs]
    res["E3_wrazliwosc_bez_duplikatow"] = {"srednia_roznica": float(np.mean(d2)), "t95": t_ci(d2),
                                           "p_signflip_margines_0.10": signflip(np.array(d2) + 0.10, rng)}
    res["rundy_poza_pomiarem"] = {t: {"bez_lidera": sum(R[(t, k)]["rounds_no_leader"] for k in pairs),
                                      "bez_wykonania": sum(R[(t, k)].get("rounds_no_exec", 0) for k in pairs),
                                      "brak_pliku": sum(R[(t, k)]["rounds_missing_file"] for k in pairs)}
                                  for t in ("on", "off")}
    # przepływ rund ENF (recenzent G4; §3.1 pierwszy zaakceptowany kod)
    xs = [x for k in pairs for x in rd[("on", k)] if x["D"] is not None]
    flow = defaultdict(lambda: [0, 0, 0])
    for x in xs:
        f = flow[(x.get("enf_outcome", "brak_wpisu"), bool(x.get("enf_debugger_after")))]
        f[0] += 1; f[1] += x["clean_narrow"]; f[2] += x["executed"]
    fa = [x for x in xs if x.get("enf_first_ok_clean_narrow") is not None]
    res["E5_przeplyw"] = {"|".join(map(str, k)): {"n": v[0], "czysto_wasko": v[1] / v[0], "wykonana": v[2] / v[0]}
                          for k, v in sorted(flow.items())}
    res["E5_pierwszy_zaakceptowany"] = {"n": len(fa),
                                        "czysto_wasko_pierwszy": float(np.mean([x["enf_first_ok_clean_narrow"] for x in fa])) if fa else None,
                                        "czysto_wasko_ostatni": float(np.mean([x["clean_narrow"] for x in fa])) if fa else None}
    # E2 koszt
    tk = [(R[("on", k)]["tokens_in"] or 0) + (R[("on", k)]["tokens_out"] or 0)
          - (R[("off", k)]["tokens_in"] or 0) - (R[("off", k)]["tokens_out"] or 0) for k in pairs]
    calls = [(R[("on", k)]["llm_calls"] or 0) - (R[("off", k)]["llm_calls"] or 0) for k in pairs]
    res["E2"] = {"tokeny_roznica_par": float(np.mean(tk)), "t95": t_ci(tk),
                 "tokeny_on": float(np.mean([(R[("on", k)]["tokens_in"] or 0) + (R[("on", k)]["tokens_out"] or 0) for k in pairs])),
                 "tokeny_off": float(np.mean([(R[("off", k)]["tokens_in"] or 0) + (R[("off", k)]["tokens_out"] or 0) for k in pairs])),
                 "wywolania_roznica_par": float(np.mean(calls))}
    # E4 wynik (dwustronnie)
    acc = [(R[("on", k)]["cv_accuracy"], R[("off", k)]["cv_accuracy"]) for k in pairs]
    acc = [a - b for a, b in acc if a is not None and b is not None]
    res["E4_cv_accuracy"] = {"n": len(acc), "srednia_roznica": float(np.mean(acc)), "t95": t_ci(acc)}
    act = {t: Counter(x["requested"] for k in pairs for x in rd[(t, k)]) for t in ("on", "off")}
    ent = {t: float(-sum(v / sum(c.values()) * math.log(v / sum(c.values())) for v in c.values())) for t, c in act.items()}
    res["E4_akcje"] = {"rozklad": {t: dict(c) for t, c in act.items()}, "entropia": ent}
    # E5 odrzucenia
    on = [R[("on", k)] for k in pairs]
    xs_on = [x for k in pairs for x in rd[("on", k)] if x.get("enf_outcome")]
    st = {t: sum((Counter(R[(t, k)].get("exec_statuses") or {}) for k in pairs), Counter()) for t in ("on", "off")}
    res["E5"] = {"wpisy_generatora": sum(r.get("enf_gen_entries", 0) for r in on),
                 "rozstrzygniecia_generatora": sum(r.get("enf_gen_decided", 0) for r in on),
                 "odrzucenia": sum(r["enf_rejections"] for r in on),
                 "rundy_z_odrzuceniem": sum(1 for x in xs_on if x["enf_n_gen"] > 1 or x["enf_outcome"] == "wykonany_mimo_odrzucen"),
                 "rundy_wg_wyniku": dict(Counter(x["enf_outcome"] for x in xs_on)),
                 "statusy_wykonan_rund_1_7": {t: dict(c) for t, c in st.items()},
                 "uwaga": "rundy z D != None; duplikaty ze statusów wykonań (duplicate*), nie z flagi compliance_log"}
    return res


def e6(runs_off, rounds_off, runs_r, rounds_r) -> dict:
    """Dryf: kontrola E wobec R na tych samych kluczach (losowania 1–3)."""
    k = lambda r: (r["coder"], r["dataset"], r["draw"])
    A = {k(r): r for r in runs_off if not r.get("plan_failed") and r["draw"] in (1, 2, 3)}
    B = {k(r): r for r in runs_r if not r.get("plan_failed") and r["draw"] in (1, 2, 3)}
    keys = sorted(set(A) & set(B))

    def rate(rounds, key):
        v = [x["clean_narrow"] for x in rounds if k(x) == key and x["D"] is not None]
        return np.mean(v) if v else None
    d_ok = [A[x]["iter_ok17"] - B[x]["iter_ok17"] for x in keys]
    d_cn = [a - b for a, b in ((rate(rounds_off, x), rate(rounds_r, x)) for x in keys) if a is not None and b is not None]
    return {"klucze": len(keys), "iter_ok17_roznica": float(np.mean(d_ok)), "iter_ok17_t95": t_ci(d_ok),
            "czysto_wasko_roznica": float(np.mean(d_cn)), "czysto_wasko_t95": t_ci(d_cn), "n_czysto": len(d_cn),
            "identyczny_kod_rundy0": float(np.mean([A[x]["code0_sha"] == B[x]["code0_sha"] for x in keys])),
            "identyczna_akcja_rundy1": float(np.mean([A[x]["req1"] == B[x]["req1"] for x in keys]))}


def p2(runs, rng, delta=0.01, with_crash=False) -> dict:
    b, ds, per = [], defaultdict(list), defaultdict(list)
    for r in runs:
        if r.get("plan_failed"):
            continue
        ks = [k for k in range(1, 8) if with_crash or k < max(r["iterations_done"], 1)]
        if len(ks) < 2:
            continue
        y = [float(r["working"][k]) for k in ks]
        bi = float(np.polyfit(ks, y, 1)[0])
        b.append(bi); ds[r["dataset"]].append(bi + delta); per[r["coder"]].append(bi)
    x = np.array(b) + delta
    return {"n": len(b), "srednie_b": float(np.mean(b)), "t95": t_ci(b), "p_signflip": signflip(x, rng),
            "wg_wykonawcy": {c: {"n": len(v), "srednie_b": float(np.mean(v)), "t95": t_ci(v)} for c, v in per.items()},
            "zbiory": dataset_sensitivity(ds)}


def _records(v):
    best, n = -1e9, 0
    for a in v:
        if a > best + 1e-12:
            n += 1; best = a
    return n


def p3(runs, rng) -> dict:
    seqs = []
    for r in runs:
        if r.get("plan_failed"):
            continue
        v = [r["acc_by_round"][k] for k in sorted(r["acc_by_round"], key=int)]
        if len(v) >= 2:
            seqs.append((r["dataset"], v))
    obs = sum(_records(v) for _, v in seqs)
    null = np.array([sum(_records(rng.permutation(v)) for _, v in seqs) for _ in range(NPERM)])
    e0 = float(null.mean())
    ds = defaultdict(list)
    for d, v in seqs:
        ds[d].append(_records(v) - np.mean([_records(rng.permutation(v)) for _ in range(200)]))
    return {"n": len(seqs), "S": obs, "E0_S": e0, "nadwyzka_na_przebieg": (obs - e0) / len(seqs),
            "H_n_opisowo": float(sum(sum(1 / i for i in range(1, len(v) + 1)) for _, v in seqs)),
            "p": float((1 + np.sum(null >= obs)) / (NPERM + 1)), "zbiory": dataset_sensitivity(ds)}


def _g(table):
    t = np.asarray(table, float)
    e = t.sum(1, keepdims=True) * t.sum(0, keepdims=True) / t.sum()
    m = t > 0
    return float(2 * np.sum(t[m] * np.log(t[m] / e[m])))


def p4(rounds, rng, blocks=False) -> dict:
    xs = [x for x in rounds if x["D"] is not None]
    cnt = Counter(x["requested"] for x in xs)
    acts = sorted(a for a, n in cnt.items() if n >= 10)
    xs = [x for x in xs if x["requested"] in acts]
    idx = {a: i for i, a in enumerate(acts)}
    lab = np.array([idx[x["requested"]] for x in xs])
    y = np.array([int(x["executed"]) for x in xs])
    strata = defaultdict(list)
    for i, x in enumerate(xs):
        strata[(tuple(x["key"]), (x["it"] >= 4) if blocks else 0)].append(i)
    strata = [np.array(v) for v in strata.values() if len(v) > 1]

    def g(l):
        t = np.zeros((len(acts), 2))
        np.add.at(t, (l, y), 1)
        return _g(t)
    obs = g(lab)
    cnt_ge = 0
    for _ in range(NPERM):
        l = lab.copy()
        for s in strata:
            l[s] = rng.permutation(l[s])
        cnt_ge += g(l) >= obs - 1e-9
    rates = {a: {"n": int(np.sum(lab == i)), "wykonana": float(y[lab == i].mean()),
                 "wilson": wilson(int(y[lab == i].sum()), int(np.sum(lab == i)))} for a, i in idx.items()}
    return {"n_rund": len(xs), "akcje": len(acts), "G": obs, "p": float((1 + cnt_ge) / (NPERM + 1)), "wg_akcji": rates,
            "poza_statystyka": {a: n for a, n in cnt.items() if n < 10}}


def holm(ps: dict, alpha=0.05) -> dict:
    order = sorted(ps, key=ps.get)
    out, stop = {}, False
    for i, k in enumerate(order):
        thr = alpha / (len(order) - i)
        rej = (not stop) and ps[k] <= thr
        stop = stop or not rej
        out[k] = {"p": ps[k], "prog": thr, "odrzucona": rej}
    return out


def cmd_stats(args) -> None:
    d = Path(args.dir)
    runs, rounds = _load(d, "runs.jsonl"), _load(d, "rounds.jsonl")
    for r in runs:      # klucze JSON → int
        if "working" in r:
            r["working"] = {int(k): v for k, v in r["working"].items()}
            r["acc_by_round"] = {int(k): v for k, v in r["acc_by_round"].items()}
    rng = np.random.default_rng(SEED)
    res = {}
    if args.family in ("A", "all"):
        res["A"] = family_a([r for r in runs if r["tag"] in ("on", "off")], [x for x in rounds if x["tag"] in ("on", "off")], rng)
    if args.family in ("B", "all"):
        rr = [r for r in runs if r["tag"] == args.b_tag]
        xr = [x for x in rounds if x["tag"] == args.b_tag]
        b = {"P2": p2(rr, rng), "P3": p3(rr, rng), "P4": p4(xr, rng)}
        b["P2_wrazliwosc_z_awariami"] = p2(rr, rng, with_crash=True)
        b["P4_wrazliwosc_bloki_rund"] = p4(xr, rng, blocks=True)
        b["holm"] = holm({k: b[k]["p" if k != "P2" else "p_signflip"] for k in ("P2", "P3", "P4")})
        res["B"] = b
    if args.family in ("A3", "all"):
        a3 = defaultdict(lambda: [0, 0, 0, 0])
        for x in rounds:
            if x["D"] is None:
                continue
            c = a3[(x["tag"], x["coder"], x["requested"])]
            c[0] += 1; c[1] += x["executed"]; c[2] += x["clean_strict"]; c[3] += x["clean_narrow"]
        res["A3"] = {"|".join(k): {"n": v[0], "wykonana": v[1] / v[0], "czysto_scisle": v[2] / v[0],
                                    "czysto_wasko": v[3] / v[0], "wilson_wykonana": wilson(v[1], v[0])}
                     for k, v in sorted(a3.items())}
    if args.e6_ref:
        rd = Path(args.e6_ref)
        rr, xr = _load(rd, "runs.jsonl"), _load(rd, "rounds.jsonl")
        res["E6"] = e6([r for r in runs if r["tag"] == "off"], [x for x in rounds if x["tag"] == "off"], rr, xr)
    Path(args.json).write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1, default=float)[:args.print_chars])


# ------------------------------------------------------------------------------------------------ opisy (extra)

def holdout_pairs(runs, paths: dict) -> dict:
    """E4: holdout parami (ENF − kontrola), dwustronnie; kategorie i naruszenia testu atrap w każdym ramieniu."""
    h = {}
    for tag, p in paths.items():
        for l in Path(p).open(encoding="utf-8"):
            r = json.loads(l)
            h[(tag, r["key"][1], r["key"][2], r["key"][4])] = r
    keys = sorted({(r["coder"], r["dataset"], r["draw"]) for r in runs if not r.get("plan_failed")})
    ok = [k for k in keys if h.get(("on", *k), {}).get("holdout_ok") and h.get(("off", *k), {}).get("holdout_ok")]
    out = {"n_par": len(ok)}
    for m in ("accuracy", "balanced_accuracy"):
        d = [h[("on", *k)][m] - h[("off", *k)][m] for k in ok]
        out[m] = {"srednia_roznica": float(np.mean(d)), "t95": t_ci(d)}
    for tag in paths:
        rs = [v for k, v in h.items() if k[0] == tag]
        out[tag] = {"n": len(rs), "kategorie": dict(Counter(r["category"] for r in rs)),
                    "naruszenia_atrap": sum(bool(r.get("violation")) for r in rs),
                    "accuracy_srednia": float(np.mean([r["accuracy"] for r in rs if r.get("holdout_ok")]))}
    return out


def _seqs(runs):
    return [[int(r["working"][k]) for k in range(1, 8)] for r in runs if not r.get("plan_failed")]


def _markov(seqs):
    t = np.zeros((2, 2))
    for s in seqs:
        for a, b in zip(s, s[1:]):
            t[a, b] += 1
    b = t[1, 0] / t[1].sum() if t[1].sum() else float("nan")
    a = t[0, 1] / t[0].sum() if t[0].sum() else float("nan")
    return t, a, b


def _ll(counts):
    c = np.asarray(counts, float)
    tot = c.sum(-1, keepdims=True)
    m = c > 0
    return float(np.sum(c[m] * np.log((c / np.where(tot == 0, 1, tot))[m])))


def a1(runs, rng, nboot=2000) -> dict:
    """A1: łańcuch Markowa rund 1–7 (działa / nie działa)."""
    from scipy import stats
    seqs = _seqs(runs)
    t, a, b = _markov(seqs)
    # rząd 0 wobec rzędu 1 na tych samych przejściach (warunkowo na pierwszej rundzie)
    nxt = t.sum(0)
    ll0, ll1 = _ll(nxt), _ll(t)
    t2 = np.zeros((2, 2, 2))
    for s in seqs:
        for x, y, z in zip(s, s[1:], s[2:]):
            t2[x, y, z] += 1
    t1b = t2.sum(0)        # rząd 1 na przejściach od rundy 3
    lr2 = 2 * (_ll(t2.reshape(4, 2)) - _ll(t1b))
    def stats_of(ss):
        tt, aa, bb = _markov(ss)
        q2 = np.zeros((2, 2, 2))
        for s_ in ss:
            for x, y_, z in zip(s_, s_[1:], s_[2:]):
                q2[x, y_, z] += 1
        return 2 * (_ll(tt) - _ll(tt.sum(0))), 2 * (_ll(q2.reshape(4, 2)) - _ll(q2.sum(0))), 1 - aa - bb
    obs = stats_of(seqs)
    null = np.array([stats_of([list(rng.permutation(s_)) for s_ in seqs]) for _ in range(nboot)])
    perm = {"p_rzad1_perm_w_przebiegu": float((1 + np.sum(null[:, 0] >= obs[0] - 1e-9)) / (nboot + 1)),
            "p_rzad2_perm_w_przebiegu": float((1 + np.sum(null[:, 1] >= obs[1] - 1e-9)) / (nboot + 1)),
            "trwalosc_H0_srednia": float(np.nanmean(null[:, 2])),
            "trwalosc_nadwyzka": float(obs[2] - np.nanmean(null[:, 2]))}
    boot = []
    for _ in range(nboot):
        s = [seqs[i] for i in rng.integers(0, len(seqs), len(seqs))]
        _, aa, bb = _markov(s)
        boot.append(1 - aa - bb)
    return {"przebiegi": len(seqs), "przejscia": t.tolist(), "a_P(nie->dziala)": a, "b_P(dziala->nie)": b,
            "trwalosc_1-a-b": 1 - a - b, "trwalosc_boot95": [float(np.nanpercentile(boot, 2.5)), float(np.nanpercentile(boot, 97.5))],
            "MTTF_rund": 1 / b if b else None, "MTTR_rund": 1 / a if a else None,
            "LR_rzad1_vs_niezaleznosc": 2 * (ll1 - ll0), "p_rzad1_chi2": float(stats.chi2.sf(2 * (ll1 - ll0), 1)),
            "LR_rzad2_vs_rzad1": float(lr2), "p_rzad2_chi2": float(stats.chi2.sf(lr2, 2)), **perm,
            "uwaga": "p z χ² łączy przebiegi o różnej dostępności (mieszanina udaje zależność); miarodajne p z permutacji "
                     "rund w przebiegu; MTTF/MTTR to średnie po mieszaninie; cenzura przy horyzoncie 7; eksploracyjne"}


def _vc_balanced(rows, y):
    """Metoda momentów, układ zrównoważony model × zbiór z powtórzeniami (losowania)."""
    A = sorted({r["coder"] for r in rows}); B = sorted({r["dataset"] for r in rows})
    cell = defaultdict(list)
    for r in rows:
        if r.get(y) is not None:
            cell[(r["coder"], r["dataset"])].append(float(r[y]))
    n = min(len(v) for v in cell.values())
    X = np.array([[cell[(i, j)][:n] for j in B] for i in A])          # a × b × n
    a, b = X.shape[:2]
    g = X.mean(); mi = X.mean((1, 2)); mj = X.mean((0, 2)); mij = X.mean(2)
    msa = b * n * np.sum((mi - g) ** 2) / (a - 1)
    msb = a * n * np.sum((mj - g) ** 2) / (b - 1)
    msab = n * np.sum((mij - mi[:, None] - mj[None, :] + g) ** 2) / ((a - 1) * (b - 1))
    mse = np.sum((X - mij[..., None]) ** 2) / (a * b * (n - 1))
    vc = {"model": max((msa - msab) / (b * n), 0), "zbior": max((msb - msab) / (a * n), 0),
          "model_x_zbior": max((msab - mse) / n, 0), "losowanie": mse}
    tot = sum(vc.values())
    return {"modele": A, "zbiory": B, "losowania_na_komorke": n,
            "skladowe": {k: float(v) for k, v in vc.items()},
            "udzialy": {k: float(v / tot) if tot else None for k, v in vc.items()},
            "udzial_losowania": float(vc["losowanie"] / tot) if tot else None,
            "ICC_powtarzalnosci": float(1 - vc["losowanie"] / tot) if tot else None}


def _vc_reml(rows, y):
    """REML, efekty losowe skrzyżowane model, zbiór, model × zbiór (układ niezrównoważony, bez obcinania danych)."""
    import pandas as pd
    import statsmodels.formula.api as smf
    df = pd.DataFrame([{"y": float(r[y]), "m": r["coder"], "z": r["dataset"], "mz": r["coder"] + "|" + r["dataset"], "g": 1}
                       for r in rows if r.get(y) is not None])
    import warnings
    mod = smf.mixedlm("y ~ 1", df, groups="g", re_formula="0",
                      vc_formula={"model": "0 + C(m)", "zbior": "0 + C(z)", "model_x_zbior": "0 + C(mz)"})
    fits = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for meth in ("lbfgs", "powell", "nm", "bfgs"):
            try:
                fits.append(mod.fit(reml=True, method=[meth], maxiter=5000))
            except Exception:
                pass
    fit = max(fits, key=lambda f: f.llf)
    vc = dict(zip(fit.model.exog_vc.names, map(float, fit.vcomp)))
    vc["losowanie"] = float(fit.scale)
    tot = sum(vc.values())
    return {"n": len(df), "skladowe": vc, "udzialy": {k: v / tot for k, v in vc.items()},
            "udzial_losowania": vc["losowanie"] / tot, "ICC_powtarzalnosci": 1 - vc["losowanie"] / tot,
            "zbiezne": bool(fit.converged), "llf": float(fit.llf)}


def _kendall_w(R):
    R = np.asarray(R, float)          # m sędziów (losowania) × n obiektów (modele), rangi
    m, n = R.shape
    s = np.sum((R.sum(0) - m * (n + 1) / 2) ** 2)
    return float(12 * s / (m ** 2 * (n ** 3 - n)))


def r1(runs, rounds) -> dict:
    """R1: powtarzalność na R, losowania 0–3."""
    from scipy.stats import rankdata
    runs = [r for r in runs if r["dataset"].endswith("__s0")]          # R: tylko s0
    rounds = [x for x in rounds if x["dataset"].endswith("__s0")]
    rs = [r for r in runs if not r.get("plan_failed")]
    rate = defaultdict(list)
    for x in rounds:
        if x["D"] is not None:
            rate[(x["coder"], x["dataset"], x["draw"])].append(x["clean_narrow"])
    for r in rs:
        v = rate.get((r["coder"], r["dataset"], r["draw"]))
        r["czysto_wasko"] = float(np.mean(v)) if v else None
    full = {(r["coder"], r["dataset"]) for r in rs}
    out = {}
    north_ds = {d for c, d in full if c.startswith("north")}
    wersje = {"5_modeli_4_zbiory": [r for r in rs if r["dataset"] in north_ds],
              "4_modele_6_zbiorow": [r for r in rs if not r["coder"].startswith("north")]}
    for nazwa, sub in wersje.items():
        out[nazwa] = {}
        for y in ("iter_ok17", "cv_accuracy", "czysto_wasko"):
            sub_y = [r for r in sub if r.get(y) is not None]
            cnt = Counter((r["coder"], r["dataset"]) for r in sub_y)
            if min(cnt.values()) < 2:
                out[nazwa][y] = {"brak": "za mało losowań w komórce"}
                continue
            zrown = len(set(cnt.values())) == 1          # momenty tylko w układzie zrównoważonym, bez obcinania
            out[nazwa][y] = {"momenty_zrownowazone": _vc_balanced(sub_y, y) if zrown else "układ niezrównoważony",
                             "REML": _vc_reml(sub_y, y), "komorki_n": sorted(set(cnt.values()))}
    # W Kendalla: ranking modeli według średniego iter_ok₁₋₇ na wspólnych zbiorach, sędziowie = losowania
    draws = sorted({r["draw"] for r in rs})
    models = sorted({r["coder"] for r in rs})
    M = [[np.mean([r["iter_ok17"] for r in rs if r["draw"] == d and r["coder"] == c and r["dataset"] in north_ds])
          for c in models] for d in draws]
    out["W_Kendalla_iter_ok17"] = {"modele": models, "losowania": draws,
                                   "W": _kendall_w([rankdata(row) for row in M])}
    # pass@k i pass^k (S0, S1) na komórkach model × zbiór, k = 1..liczba losowań
    pk = {}
    for s in ("s0", "s1"):
        cells = defaultdict(list)
        for r in runs:
            if not r.get("plan_failed"):          # §8 pkt 3: nieudane plany wyłączone wszędzie
                cells[(r["coder"], r["dataset"])].append(bool(r.get(s)))
        res = {}
        for k in range(1, len(draws) + 1):
            from math import comb
            at, ca = [], []
            for v in cells.values():
                n, c = len(v), sum(v)
                if n < k:
                    continue
                at.append(1 - comb(n - c, k) / comb(n, k))
                ca.append(comb(c, k) / comb(n, k))
            res[k] = {"pass@k": float(np.mean(at)), "pass^k": float(np.mean(ca))}
        pk[s] = res
    out["pass_k"] = pk
    return out


def cmd_extra(args) -> None:
    rng = np.random.default_rng(SEED)
    res = {}

    def load(d):
        runs, rounds = _load(Path(d), "runs.jsonl"), _load(Path(d), "rounds.jsonl")
        for r in runs:
            if "working" in r:
                r["working"] = {int(k): v for k, v in r["working"].items()}
        return runs, rounds
    if args.e and args.holdout:
        er, _ = load(args.e)
        res["E4_holdout"] = holdout_pairs([r for r in er if r["tag"] == "on"],
                                          dict(s.split(":", 1) for s in args.holdout))
    if args.m:
        mr, _ = load(args.m)
        res["A1_M"] = a1(mr, rng)
        res["A1_M_przekatna"] = a1([r for r in mr if r["key"][0] == r["key"][1]], rng)
    if args.r:
        rr, xr = load(args.r)
        res["A1_R_los1-3"] = a1(rr, rng)
        if args.r0:
            r0, x0 = load(args.r0)
            r0 = [r for r in r0 if r["key"][0] == r["key"][1]]
            x0 = [x for x in x0 if x["key"][0] == x["key"][1]]
            res["R1"] = r1(rr + r0, xr + x0)
    Path(args.json).write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1, default=float)[:args.print_chars])


def main() -> None:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    e = sp.add_parser("extract")
    e.add_argument("--source", nargs="+", required=True,
                   help="tag:katalog_z_loops.jsonl[:korzen_kodu1,korzen_kodu2] (korzenie z podkatalogiem loops/)")
    e.add_argument("--draws", nargs="*", type=int)
    e.add_argument("--out", required=True)
    s = sp.add_parser("stats")
    s.add_argument("--dir", required=True)
    s.add_argument("--family", default="all", choices=["A", "B", "A3", "all"])
    s.add_argument("--b-tag", default="R")
    s.add_argument("--e6-ref", help="katalog extract dla R (E6)")
    s.add_argument("--json", required=True)
    s.add_argument("--print-chars", type=int, default=4000)
    x = sp.add_parser("extra")
    x.add_argument("--e"); x.add_argument("--holdout", nargs="*", help="on:plik off:plik")
    x.add_argument("--m"); x.add_argument("--r"); x.add_argument("--r0", help="extract M, losowanie 0 (main)")
    x.add_argument("--json", required=True)
    x.add_argument("--print-chars", type=int, default=6000)
    args = ap.parse_args()
    {"extract": cmd_extract, "stats": cmd_stats, "extra": cmd_extra}[args.cmd](args)


if __name__ == "__main__":
    main()
