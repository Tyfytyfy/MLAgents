"""Planista A x wykonawca B na całym grafie (przekątna: jeden model).

Dwa etapy, żeby serwer z jednym modelem naraz nie przeładowywał go przy każdym zamówieniu:

    plan  --model A                   data_agent -> target_agent -> feature_agent, stan na dysk
    code  --model B --iterations 8    cały graf od generatora: kod, debugger, walidacja, pętla (loops.jsonl)
    code  --model B                   tylko iteracja 0: kontrole bez planu i z planem z reguł (orders.jsonl)

W pętli feature_agent (4 z 9 akcji) działa na modelu B. Istniejące klucze są pomijane (wznawianie).
Awaria serwera i błąd obudowy zatrzymują przebieg i nie są wynikiem; awaria roli zostaje w mianowniku.
"""

import argparse
import fcntl
import gzip
import hashlib
import json
import os
import pickle
import re
import shutil
import time
import traceback
from pathlib import Path

import pandas as pd
import yaml

ROLES = ("code_execution_agent", "code_generator_agent", "data_agent", "debugger_agent", "expand_space",
         "explanation_agent", "feature_agent", "improvement_agent", "question_generation_agent",
         "search_validator_agent", "target_agent", "validation_agent")
REPS = 1            # planów na (model, zbiór__podział)
TEMPERATURE = 0.7
EXECUTION_TIMEOUT = 300
MAX_DEBUG = 3
INFRA = ("APIConnectionError", "ConnectError", "InternalServerError", "RateLimitError", "NotFoundError",
         "AuthenticationError", "PermissionDeniedError", "RemoteProtocolError", "ReadError", "APIError",
         "JSONDecodeErrorFromServer")
MAX_TOKENS, MAX_RETRIES = 16384, 1   # z zapasem na tok rozumowania; ten sam limit dla wszystkich konfiguracji
THINK = "+think"                     # konfiguracja = model + tryb myślenia, np. qwen3.8:27b+think
THINK_EFFORT = "medium"
INFRA_TRIES, INFRA_WAIT = 3, 30
MAX_TIMEOUTS = 3    # tyle przekroczeń czasu z rzędu to już zawieszony serwer, a nie wynik modelu


def slug(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9.]+", "_", model)


def split_config(config: str) -> tuple[str, str]:
    """`qwen3.8:27b+think` -> ('qwen3.8:27b', 'medium'); bez przyrostka myślenie wyłączone ('none')."""
    return (config[:-len(THINK)], THINK_EFFORT) if config.endswith(THINK) else (config, "none")


def isolate(config: str) -> None:
    """Jedna konfiguracja (model + tryb myślenia) we wszystkich rolach: .env nie może tego nadpisać."""
    model, effort = split_config(config)
    for role in ROLES:
        os.environ[f"LLM_MODEL_{role.upper()}"] = ""
    os.environ.update(LLM_PROVIDER="ollama", LLM_MODEL=model, MLAGENTS_LOCAL_ONLY="1",
                      MLAGENTS_ALL_TEMPERATURE=str(TEMPERATURE), LOCAL_MAX_TOKENS=str(MAX_TOKENS),
                      LOCAL_MAX_RETRIES=str(MAX_RETRIES), LOCAL_REASONING_EFFORT=effort,
                      LANGCHAIN_TRACING_V2="false", LANGSMITH_TRACING="false")
    for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "CLAUDE_API_KEY", "TAVILY_API_KEY",
                "LANGCHAIN_API_KEY", "LANGSMITH_API_KEY"):
        os.environ[key] = ""
    from mlagents import llm
    wrong = {r: llm._provider_and_model(r) for r in ROLES if llm._provider_and_model(r) != ("ollama", model)}
    assert not wrong, f"role z innym modelem: {wrong}"


def check_served(model: str) -> dict | None:
    """Serwer musi mieć dokładnie ten model: llama.cpp zignorowałby nazwę i odpowiadał innym."""
    import urllib.request
    url = os.environ["OLLAMA_BASE_URL"].rstrip("/") + "/models"
    try:
        req = urllib.request.Request(url, headers={"Authorization": "Bearer " + os.getenv("OLLAMA_API_KEY", "ollama")})
        names = {m["id"] for m in json.load(urllib.request.urlopen(req, timeout=20))["data"]}
    except Exception as exc:
        raise SystemExit(f"ZATRZYMANE: serwer modeli nie odpowiada ({url}): {exc}")
    if not {model, model + ":latest"} & names:
        raise SystemExit(f"ZATRZYMANE: serwer nie ma modelu {model}; ma {sorted(names)}")
    try:        # Ollama: digest i kwantyzacja do manifestu (tag może zmienić znaczenie)
        tags = json.load(urllib.request.urlopen(url.rsplit("/v1", 1)[0] + "/api/tags", timeout=20))["models"]
        return next(({k: t.get(k) for k in ("name", "digest", "size", "details")} for t in tags
                     if t["name"] in (model, model + ":latest")), None)
    except Exception:
        return None


def set_context(events: Path, seed_base: str, **ctx) -> None:
    os.environ.update(MLAGENTS_LLM_EVENTS=str(events), MLAGENTS_SEED_BASE=seed_base,
                      MLAGENTS_LLM_CONTEXT=json.dumps(ctx))


NO_LLM_ROLES = ("improvement", "validation")       # Thompson i próg: wyjątek w nich to błąd obudowy, nie modelu


def failing_role(exc: BaseException) -> str:
    """Rola z najgłębszej ramki agenta w śladzie wyjątku. W `code_execution` model odpowiada tylko za analizę błędu
    (wywołanie LLM); wyjątek w samym wykonaniu, szablonie czy teście dymnym to obudowa."""
    frames = [fr.filename.replace("\\", "/") for fr in traceback.extract_tb(exc.__traceback__)]
    role, depth = "framework", -1
    for i, f in enumerate(frames):
        m = re.search(r"mlagents/agents/(\w+)_agent\.py", f)
        if m:
            role, depth = m.group(1), i
    if role in NO_LLM_ROLES:
        return "framework"
    if role == "code_execution" and not any(x in f for f in frames[depth + 1:] for x in ("langchain", "openai", "httpx")):
        return "framework"
    return role


def read_rows(path: Path) -> list[dict]:
    """Jeden ważny wiersz na klucz: bez infra, bez unieważnionych (void), bez uciętego ostatniego wiersza."""
    if not path.exists():
        return []
    rows = {}
    for line in path.open(encoding="utf-8"):
        try:
            r = json.loads(line)
        except ValueError:      # proces ubity w trakcie zapisu
            continue
        key = tuple(r["key"])
        if r.get("void"):
            rows.pop(key, None)
        elif not r.get("infra"):
            if key in rows and rows[key].get("category") in ("timeout", "evaluator"):
                rows[key] = r           # ponowna ocena holdoutu po przekroczeniu czasu
            rows.setdefault(key, r)
    return list(rows.values())


def done_keys(path: Path) -> set:
    return {tuple(r["key"]) for r in read_rows(path)}


def append(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        fcntl.flock(f, fcntl.LOCK_EX)      # kilka procesów (zbiory rozłączne) pisze do jednego pliku
        f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def datasets(suite: Path) -> list[str]:
    return sorted(p.parent.name for p in suite.glob("*/config.yaml"))


def initial_state(suite: Path, name: str, rep: int, out: Path) -> dict:
    from experiments.run_controller_study import build_state
    from mlagents.meta.features import extract_meta_features
    cfg = yaml.safe_load((suite / name / "config.yaml").read_text(encoding="utf-8"))
    cfg["_dataset_path"] = suite / name / cfg["dataset_path"]
    meta = extract_meta_features(pd.read_csv(cfg["_dataset_path"]), cfg["target_column"])
    return build_state(cfg, meta, "thompson", rep, None, out, max_iterations=1, enable_portfolio=False,
                       generator_temperature=TEMPERATURE, ignore_stop_target=True, mask_mode="feasibility_only", bernoulli=True,
                       execution_timeout=EXECUTION_TIMEOUT, protocol="cv10", executor_fixes=True)


def plan_workflow():
    from langgraph.constants import END
    from langgraph.graph import StateGraph
    from mlagents.agents.data_agent import data_agent_node
    from mlagents.agents.feature_agent import feature_agent_node
    from mlagents.agents.target_agent import target_agent_node
    from mlagents.state import MLState
    g = StateGraph(MLState)
    g.add_node("data_agent", data_agent_node)
    g.add_node("target_agent", target_agent_node)
    g.add_node("feature_agent", feature_agent_node)
    g.set_entry_point("data_agent")
    g.add_edge("data_agent", "target_agent")
    g.add_edge("target_agent", "feature_agent")
    g.add_edge("feature_agent", END)
    return g.compile()


def error_row(exc: Exception) -> dict:
    """Wyjątek roli to wynik modelu. Awaria serwera i błąd naszej obudowy (poza rolami) nie są
    wynikiem modelu: wiersz dostaje `infra`, a przebieg się zatrzymuje (patrz stop_on_infra)."""
    kind, role = type(exc).__name__, failing_role(exc)
    if kind == "GraphRecursionError":      # pętla napraw bez końca to zachowanie modelu
        role = "loop"
    return {"ok": False, "infra": kind in INFRA or role == "framework", "role": role,
            "error": f"{kind}: {str(exc)[:300]}"}


_timeouts: list = []


def record(log: Path, row: dict) -> None:
    """Zapis wiersza. Pojedyncze przekroczenie czasu to wynik modelu; seria z rzędu to awaria serwera,
    więc jej wiersze są unieważniane (pójdą od nowa), a przebieg się zatrzymuje."""
    append(log, row)
    if "APITimeoutError" in (row.get("error") or ""):
        _timeouts.append(row["key"])
    else:
        _timeouts.clear()
    if len(_timeouts) >= MAX_TIMEOUTS:
        for key in _timeouts:
            append(log, {"key": key, "void": True})
        raise SystemExit(f"ZATRZYMANE: {len(_timeouts)} przekroczenia czasu z rzędu, sprawdź serwer")
    if row.get("infra"):
        raise SystemExit(f"ZATRZYMANE, to nie wynik modelu: {row['role']}: {row['error']}")


def with_retries(fn):
    """Awarię połączenia ponawiamy z przerwą; dopiero trwała zatrzymuje przebieg. Numer próby trafia do zdarzeń,
    żeby koszt liczyć tylko z próby, która dała wynik."""
    for attempt in range(INFRA_TRIES):
        ctx = json.loads(os.environ.get("MLAGENTS_LLM_CONTEXT") or "{}")
        os.environ["MLAGENTS_LLM_CONTEXT"] = json.dumps({**ctx, "attempt": attempt})
        out = fn()
        out["attempt"] = attempt
        if not (out.get("infra") and out.get("role") != "framework") or attempt == INFRA_TRIES - 1:
            return out
        time.sleep(float(os.getenv("WORLDCIST_INFRA_WAIT", INFRA_WAIT)))


def last_state(graph, st: dict, limit: int):
    """Graf krok po kroku: przy wyjątku zostaje ostatni stan (kod i próby nie giną)."""
    cur, exc = st, None
    try:
        for cur in graph.stream(st, {"recursion_limit": limit}, stream_mode="values"):
            pass
    except Exception as e:
        traceback.print_exc()
        exc = e
    return cur, exc


def check_plan(st: dict) -> str | None:
    """Plan niezdatny do użycia to porażka analizy, nie kodera. Zwraca rolę albo None; przy okazji porządkuje typy."""
    fe, ta = st.get("feature_engineering") or {}, st.get("target_analysis") or {}
    if not any(fe.get(k) for k in ("plan", "preprocessing_steps", "encoding_method", "scaling_method")):
        return "feature"
    drop = fe.get("features_to_drop")
    fe["features_to_drop"] = [c for c in drop if isinstance(c, str)] if isinstance(drop, list) else []
    algos = ta.get("recommended_algorithms") or []
    if not isinstance(algos, list) or not algos or not all(isinstance(a, dict) and a.get("name") for a in algos):
        return "target"
    ta["recommended_algorithms"] = [{**{k: "" for k in ("reason", "import", "model_code")}, **a} for a in algos]
    return None


def missing_text(df: pd.DataFrame, target: str) -> str:
    miss = df.drop(columns=[target]).isna().sum()
    return ", ".join(f"{c}: {n}" for c, n in miss[miss > 0].items()) or "no missing"


NO_LLM = ("none", "default")


def no_llm_plan(kind: str, st: dict) -> dict:
    """Poziomy bez LLM: `none` (koder bez planu) i `default` (plan z reguł). Opis danych policzony z pliku."""
    df = pd.read_csv(st["data_file_path"])
    target = st["target_column"]
    X = df.drop(columns=[target])
    cat = [c for c in X if not pd.api.types.is_numeric_dtype(X[c])]
    st["data_analysis"] = {
        "profile": f"{len(df)} rows, {X.shape[1]} features ({len(cat)} categorical), {df[target].nunique()} classes",
        "columns": list(X.columns), "types": f"categorical: {cat}; the rest numeric",
        "missing": missing_text(df, target),
        "outliers": "", "class_balance": str(df[target].value_counts().to_dict())}
    st["target_analysis"] = {"target_variable": target, "problem_type": "classification", "target_analysis": "",
                             "recommended_algorithms": [] if kind == "none" else [
                                 {"name": "HistGradientBoostingClassifier", "reason": "default choice",
                                  "import": "from sklearn.ensemble import HistGradientBoostingClassifier",
                                  "model_code": "HistGradientBoostingClassifier(random_state=42)"}]}
    st["optimization_config"] = {}
    st["feature_engineering"] = {"omit_plan": True} if kind == "none" else {
        "plan": "Impute missing values, encode categorical features, scale numeric features.",
        "preprocessing_steps": ["impute numeric with median", "impute categorical with most frequent",
                                "encode categorical features", "scale numeric features"],
        "encoding_method": "OneHotEncoder" if cat else "none", "scaling_method": "StandardScaler",
        "features_to_drop": []}
    return st


def run_plan(args) -> None:
    log = args.out / "plans.jsonl"
    done = done_keys(log)
    graph = None if args.model in NO_LLM else plan_workflow()
    for name in args.datasets or datasets(args.suite):
        for rep in range(args.reps):
            key = [slug(args.model), name, rep]
            if tuple(key) in done:
                continue
            set_context(args.out / "events.jsonl", "plan|" + "|".join(map(str, key)), stage="plan",
                        planner=args.model, coder=None, dataset=name, rep=rep, key=key)
            t0 = time.time()

            def one():
                st, exc = initial_state(args.suite, name, rep, args.out / "runs"), None
                if graph is None:
                    st = no_llm_plan(args.model, st)
                else:
                    st, exc = last_state(graph, st, 20)
                if exc is not None:
                    return error_row(exc)
                st = dict(st)
                # szablon bierze "No columns contain missing values." za braki; liczymy je z pliku dla wszystkich
                df = pd.read_csv(st["data_file_path"])
                st["data_analysis"] = {**st["data_analysis"], "missing": missing_text(df, st["target_column"])}
                bad = None if args.model == "none" else check_plan(st)
                if bad:
                    return {"ok": False, "infra": False, "role": bad, "error": "plan niezdatny do użycia",
                            "plan": st.get("feature_engineering")}
                path = args.out / "plans" / slug(args.model) / f"{name}__r{rep}.pkl.gz"
                path.parent.mkdir(parents=True, exist_ok=True)
                with gzip.open(path, "wb") as f:
                    pickle.dump(st, f)
                return {"ok": True, "plan": st["feature_engineering"], "llm_metric": st["optimization_config"],
                        "algorithms": [a.get("name") for a in st["target_analysis"].get("recommended_algorithms") or []],
                        "path": str(path.relative_to(args.out))}

            row = with_retries(one)
            record(log, {"key": key, "planner": args.model, "dataset": name, "rep": rep,
                         "seconds": round(time.time() - t0, 1), **row})


def msgs(state: dict, kind: str) -> list[dict]:
    rows = [m.additional_kwargs if hasattr(m, "additional_kwargs") else m for m in state.get("messages") or []]
    return [d for d in rows if d.get("type") == kind]


def collect(final: dict, run_dir: str) -> dict:
    """Wynik przebiegu z ostatniego stanu i z dysku. S0: pierwsza próba w iteracji dała wynik; S1: którakolwiek.
    Sukces wymaga wyniku liczbowego (kod kończący się sys.exit(0) nim nie jest). `generator_code` to PIERWSZA
    odpowiedź generatora, także pusta: debugger nie widzi planu, więc zgodność z planem liczy się tylko na niej."""
    trials = final.get("trial_log") or []
    execs = [{"status": d.get("execution_status"), "iteration": d.get("iteration"),
              "error": (d.get("error_details") or "")[:200] if d.get("execution_status") != "success" else None}
             for d in msgs(final, "code_execution")]
    codes = [d.get("generated_code") if isinstance(d.get("generated_code"), str) else ""
             for d in msgs(final, "code_generation")]
    per_iter = {}
    for t in trials:
        it = per_iter.setdefault(t["iteration"], [])
        it.append(t.get("status") == "success" and t.get("accuracy") is not None)
    it0 = per_iter.get(0, [])
    first = bool(execs) and execs[0]["status"] == "success" and bool(it0) and it0[0]
    disk = []
    path = Path(run_dir) / "trial_log.jsonl"
    if path.exists():
        disk = [r for r in map(json.loads, path.open(encoding="utf-8")) if r.get("status") == "success"
                and r.get("accuracy") is not None and (Path(run_dir) / f"code_{r['iteration']}_{r['revision']}.py").exists()]
    best = max(disk, key=lambda r: r["accuracy"], default=None)    # wybór jak w pętli: wynik walidacji na train
    final_code = (Path(run_dir) / f"code_{best['iteration']}_{best['revision']}.py").read_text(encoding="utf-8") if best else None
    comp = []
    cpath = Path(run_dir) / "compliance_log.jsonl"
    if cpath.exists():      # zgodność z zamówioną akcją (ε), iteracje >= 1
        comp = [{k: r.get(k) for k in ("iteration", "revision", "requested", "compliant", "duplicate")}
                for r in map(json.loads, cpath.open(encoding="utf-8"))]
    epath = Path(run_dir) / "enf_log.jsonl"      # ramię ENF: decyzje detektora AST (protokół PAR §6.2)
    enf = [json.loads(l) for l in epath.open(encoding="utf-8")] if epath.exists() else []
    return {"s0": first, "s1": any(it0), "attempts": len(execs), "executions": execs,
            "iterations_done": int(final.get("iteration_count") or 0) + (0 if final.get("iteration_count") else bool(per_iter)),
            "compliance": comp, "enf": enf, "iter_s0": {k: v[0] for k, v in per_iter.items()},
            "iter_s1": {k: any(v) for k, v in per_iter.items()},
            # iteracje zakończone wyłącznie duplikatem już ocenionego kodu (protokół §3: nie liczą się jako działający NOWY kod)
            "iter_dup_only": sorted({e["iteration"] for e in execs if e["iteration"] is not None
                                     and str(e["status"]).startswith("duplicate")} - set(per_iter)),
            "trajectory": [[t["iteration"], t["accuracy"]] for t in trials if t.get("status") == "success"],
            "cv_accuracy": best["accuracy"] if best else None, "best_iteration": best["iteration"] if best else None,
            # iteracja 0 kończy się na pierwszym sukcesie, więc ostatni zapisany code_0_* to działający kod iteracji 0
            "it0_code": (sorted(Path(run_dir).glob("code_0_*.py"))[-1].read_text(encoding="utf-8")
                         if any(it0) and list(Path(run_dir).glob("code_0_*.py")) else None),
            "generator_code": codes[0] if codes else None,
            "generator_empty": bool(codes) and not (codes[0] or "").strip(), "final_code": final_code}


def run_orders(args) -> None:
    """Jeden plan -> jeden wykonawca. `--iterations 1`: generator i debugger; więcej: cały graf z pętlą."""
    from mlagents.agents.code_execution_agent import get_solutions_dir
    from mlagents.workflow import create_ml_workflow, create_replay_workflow
    loop = args.iterations > 1
    log = args.out / ("loops.jsonl" if loop else "orders.jsonl")
    graph = create_ml_workflow(entry="code_generator_agent") if loop else create_replay_workflow("prompt")
    done = done_keys(log)
    for row in read_rows(args.out / "plans.jsonl"):
        if (args.datasets and row["dataset"] not in args.datasets) or (args.planners and row["planner"] not in args.planners):
            continue
        if row["rep"] >= args.reps:
            continue
        for draw in range(args.draws):
            key = [slug(row["planner"]), slug(args.model), row["dataset"], row["rep"], draw]
            if tuple(key) in done:
                continue
            base = {"key": key, "planner": row["planner"], "coder": args.model, "dataset": row["dataset"],
                    "rep": row["rep"], "draw": draw, "iterations": args.iterations}
            if not row["ok"]:      # analiza padła: wykonawca nie ma od czego zacząć
                append(log, {**base, "ok": False, "role": row["role"], "error": "plan: " + row["error"],
                             "plan_failed": True, "s0": False, "s1": False, "iterations_done": 0})
                continue
            set_context(args.out / "events.jsonl", "code|" + "|".join(map(str, key)), stage="loop" if loop else "code",
                        planner=row["planner"], coder=args.model, dataset=row["dataset"], rep=row["rep"], draw=draw, key=key)
            cfg = yaml.safe_load((args.suite / row["dataset"] / "config.yaml").read_text(encoding="utf-8"))
            t0 = time.time()

            def one():
                with gzip.open(args.out / row["path"], "rb") as f:
                    st = pickle.load(f)
                run = args.out / ("loops" if loop else "runs") / slug(row["planner"]) / slug(args.model) / f"r{row['rep']}_d{draw}"
                st.update(data_file_path=str(args.suite / row["dataset"] / cfg["dataset_path"]), change_focus=None,
                          current_best_solution=None, replay_index=draw, duplicate_check="executed",
                          # ziarno z pełnego klucza: inne dla każdego planisty, zbioru i wykonawcy, nigdy 0
                          # (improvement_agent mnoży je przez 10 000 i podaje do numpy: musi być < 429 496)
                          controller_seed=1 + int(hashlib.sha256("|".join(map(str, key)).encode()).hexdigest(), 16) % 400_000,
                          generator_temperature=TEMPERATURE, max_debug_attempts=MAX_DEBUG, max_iterations=args.iterations,
                          execution_timeout=EXECUTION_TIMEOUT,
                          # metryka główna z konfiguracji, nie z odpowiedzi modelu
                          optimization_config={**(st.get("optimization_config") or {}), "primary_metric": "accuracy",
                                               "metric_direction": "maximize", "target_value": None},
                          solutions_base_dir=str(run),
                          # ramie ENF (par_automation/protokol_v2.md §6): odrzucanie kodu detektorem AST
                          **({"enforce_contract": True, "contract_detector": "ast"} if args.enforce_ast else {}))
                shutil.rmtree(run / row["dataset"], ignore_errors=True)      # resztki przerwanego przebiegu
                final, exc = last_state(graph, st, 60 * args.iterations)
                out = collect(final, get_solutions_dir(st))
                return {"ok": True, **out} if exc is None else {**out, **error_row(exc), "s0": out["s0"], "s1": out["s1"]}

            record(log, {**base, **with_retries(one), "seconds": round(time.time() - t0, 1)})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["plan", "code"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--suite", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--datasets", nargs="+")
    ap.add_argument("--reps", type=int, default=REPS)
    ap.add_argument("--draws", type=int, default=1, help="kodów na plan")
    ap.add_argument("--iterations", type=int, default=1, help="1: tylko przekazanie planu; więcej: cały graf")
    ap.add_argument("--planners", nargs="+")
    ap.add_argument("--enforce-ast", action="store_true",
                    help="ramię ENF: wymuszanie wykonania zamówionej akcji detektorem AST (PAR, protokół §6)")
    args = ap.parse_args()
    args.out, args.suite = args.out.resolve(), args.suite.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    if not (args.stage == "plan" and args.model in NO_LLM):
        isolate(args.model)
        info = check_served(split_config(args.model)[0])
        append(args.out / "models.jsonl", {"key": [args.stage, args.model, time.strftime("%Y-%m-%dT%H:%M:%S")],
                                           "model": args.model, "served": info})
    (run_plan if args.stage == "plan" else run_orders)(args)


if __name__ == "__main__":
    main()
