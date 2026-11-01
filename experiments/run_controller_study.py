"""
Porównanie kontrolerów pętli poprawy: bezkontekstowy Thompson Sampling (stan obecny)
vs kontekstowy LinTS na metacechach zbioru + stanie przebiegu.

Każdy przebieg = jeden (kontroler, seed, zbiór). Wyniki lądują w osobnym drzewie,
żeby nie mieszać się z historycznymi wynikami z benchmark_runner.

Regimy stanu kontrolera:
  thompson         — stan resetowany dla każdego zbioru (dokładnie jak dziś w repo)
  lints            — stan dzielony między zbiorami w obrębie seeda; to jest sedno
                     kontekstowego wariantu: model uczy się, które strategie działają
                     przy jakich metacechach, więc musi zobaczyć więcej niż jeden zbiór
  thompson_shared  — bezkontekstowy, ale ze stanem dzielonym; ramię kontrolne,
                     które oddziela wpływ "kontekstu" od wpływu "transferu między zbiorami"

Użycie:
    python -m experiments.run_controller_study
    python -m experiments.run_controller_study --arms thompson lints thompson_shared --seeds 0 1 2
    python -m experiments.run_controller_study --dry-run
"""

import argparse
import json
import os
import sys
import traceback
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import yaml
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mlagents.meta.features import extract_meta_features
from mlagents.paths import RESULTS_DIR, SUITE_CC18, SUITE_CTR23, SUITE_MGR26
from mlagents.utils.data_utils import create_data_summary_from_string
from mlagents.codegen.evaluation_template import CANONICAL_PROTOCOL_MARKER, enforce_evaluation_protocol
from mlagents.codegen.report_eval import REPORT_SEEDS, TIME_LIMIT as REPORT_TIME_LIMIT, report_eval
from analysis.history_ensemble import collect_members, evaluate as ensemble_evaluate, summarize as ensemble_summary
from mlagents.workflow import create_ml_workflow, create_surrogate_workflow

load_dotenv()

STUDY_DIR = RESULTS_DIR / "controller_study"

# Zbiory wybrane na podstawie historycznych wyników: niski sufit baseline'u,
# wysoka wariancja agenta między przebiegami, trzy różne profile danych.
SUITES = {"cc18": SUITE_CC18, "ctr23": SUITE_CTR23, "mgr_26": SUITE_MGR26}

# Zbiory z OpenML-CC18 wybrane sondażem analysis/suite_difficulty.py: wszystkie trudne
# (las losowy 0.52-0.59) i maksymalnie rozsunięte na metacechach, które kontekst rozróżnia.
DEFAULT_SUITE = "cc18"
EXECUTION_TIMEOUT = 900   # sekundy na jedno wykonanie wygenerowanego kodu
DEFAULT_DATASETS = ["cmc", "steel-plates-fault", "mfeat-morphological"]

# arm -> (nazwa kontrolera, czy stan przechodzi między zbiorami)
ARMS = {
    "thompson":        ("thompson", False),
    "lints":           ("lints",    True),
    "thompson_shared": ("thompson", True),
    # Ramię kontrolne bez uczenia. Symulacja na siatce 480 pokazała, że bandyta po polach
    # przegrywa z losowym przeszukiwaniem przy każdym budżecie; to ramię sprawdza ten
    # wniosek na działającym systemie, gdzie akcję wykonuje LLM, a nie mutacja.
    "random":          ("random",   False),
    # Generator z narzedziami: ten sam sterownik (thompson), ten sam graf, inny generator.
    # Rozni sie od 'thompson' JEDNA rzecza - zeby dalo sie przypisac efekt.
    "thompson_tools":  ("thompson", False),
    # Ramie surogatowe: inny GRAF, nie inny kontroler. Bez code_generator_agent,
    # bez improvement_agent, bez funkcji nagrody. Zmierzone offline na siatce 480
    # (analysis/surrogate_validation.py, 40 seedow): z sonda jako planem startowym
    # trafia w optimum siatki w 100% przebiegow przy budzecie 30 na wszystkich
    # trzech zbiorach; bez sondy przy budzecie 60 to 82/52/85%.
    "surrogate":       ("surrogate", False),
    # Ramiona rozszerzonej przestrzeni. Roznica miedzy nimi to CALA wartosc modelu
    # jezykowego jako proponenta: bez ramienia ze stala lista nie da sie jej odroznic
    # od "wieksza przestrzen pomaga".
    "surrogate_fixed": ("surrogate", False),
    "surrogate_llm":   ("surrogate", False),
    # Stala lista + komponenty z rejestru (mlagents/components/store). Roznica wobec
    # surrogate_fixed = wartosc komponentow spoza sklearn/imblearn, niezaleznie od tego,
    # kto je napisal (czlowiek czy LLM narzedziem define_component).
    "surrogate_components": ("surrogate", False),
    # Ablacja: ten sam generator z narzedziami, sterownik losowy. Izoluje wklad SAMEGO
    # sterownika - roznica wobec thompson_tools to wartosc uczenia sie, a nie narzedzi.
    "random_tools":    ("random", False),
}

# Tryb rozszerzania przestrzeni dla kazdego ramienia.
EXPANSION_BY_ARM = {"surrogate": "off", "surrogate_fixed": "fixed", "surrogate_llm": "llm",
                    "surrogate_components": "components"}


def load_config(suite_dir: Path, name: str) -> dict:
    cfg_path = suite_dir / name / "config.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Brak config.yaml dla {name}: {cfg_path}")
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg["_name"] = name
    cfg["_dataset_path"] = suite_dir / name / cfg["dataset_path"]
    return cfg


def build_state(cfg: dict, meta: dict, controller: str, seed: int,
                controller_state: dict | None, solutions_dir: Path, max_iterations: int,
                enable_portfolio: bool = True, portfolio_with_scalers: bool = False,
                reward_fn: str = "headroom", expansion_mode: str = "off",
                enforce_contract: bool = False, controller_prior: str = "flat",
                validation_mode: str = "threshold", action_coverage: bool = False,
                eta: float | None = None, bernoulli: bool = False, mask_mode: str = "full",
                generator_temperature: float = 0.0, ignore_stop_target: bool = False,
                cap_target: bool = False, execution_timeout: int = EXECUTION_TIMEOUT,
                protocol: str = "cv10", split_seed: int = 42,
                executor_fixes: bool = False, snapshot_states: bool = False) -> dict:
    df = pd.read_csv(cfg["_dataset_path"])
    return {
        "dataset_name": cfg["dataset_name"],
        "data_file_path": str(cfg["_dataset_path"]),
        "target_column": cfg.get("target_column"),
        "enforce_contract": enforce_contract,
        "controller_prior": controller_prior,
        "action_coverage": action_coverage,
        "eta": eta,
        "bernoulli_updates": bernoulli,
        "mask_mode": mask_mode,
        "generator_temperature": generator_temperature,
        "ignore_stop_target": ignore_stop_target,
        "cap_target": cap_target,
        "protocol": protocol,
        "executor_fixes": executor_fixes,
        "snapshot_states": snapshot_states,
        "split_seed": split_seed,
        "validation_mode": validation_mode,
        "data_summary": create_data_summary_from_string(df.to_csv(index=False)),
        "user_objective": cfg["objective"],
        "dataset_description": cfg.get("dataset_description", ""),
        "iteration_count": 0,
        "max_iterations": max_iterations,
        "max_debug_attempts": cfg.get("max_debug_attempts", 3),
        "debug_count": 0,
        "messages": [],
        "improvement_history": [],
        "data_analysis": {},
        "target_analysis": {},
        "optimization_config": {},
        "feature_engineering": {},
        "solution_history": [],
        "current_best_solution": None,
        "change_focus": None,
        "execution_time": timedelta(0),
        "total_tokens": 0,
        "feature_importance": {},
        "validation_questions": {},
        "research_results": [],
        "search_validation_results": {},
        "solutions_base_dir": str(solutions_dir),
        # budżet czasowy na wykonanie kodu — porównywalny z limitem baseline'ów AutoML
        "execution_timeout": execution_timeout,
        # --- sterowanie pętlą poprawy ---
        "controller_name": controller,
        "controller_seed": seed,
        "controller_state": controller_state,
        "dataset_meta": meta,
        "last_context": None,
        # --- sonda portfelowa (deterministyczna, przed pętlą) ---
        "expansion_mode": expansion_mode,
        "enable_portfolio": enable_portfolio,
        "portfolio_with_scalers": portfolio_with_scalers,
        "reward_fn": reward_fn,
    }


def summarize(final_state: dict, cfg: dict, arm: str, seed: int) -> dict:
    messages = final_state.get("messages", [])
    best = final_state.get("current_best_solution") or {}
    metrics = best.get("model_metrics", {})

    successes = failures = 0
    for m in messages:
        d = m.additional_kwargs if hasattr(m, "additional_kwargs") else (m if isinstance(m, dict) else {})
        if d.get("type") == "code_execution":
            if d.get("execution_status") == "success":
                successes += 1
            elif d.get("execution_status") == "error":
                failures += 1

    history = [s.get("accuracy", 0) for s in final_state.get("solution_history", [])]
    opt = final_state.get("optimization_config") or {}

    trials = [t for t in (final_state.get("trial_log") or []) if t.get("contract_ok") is not None]
    contract_compliance = (sum(1 for t in trials if t["contract_ok"]) / len(trials)) if trials else None
    portfolio = final_state.get("portfolio_results") or []
    portfolio_best = max((r["accuracy"] for r in portfolio), default=None)

    return {
        "arm": arm,
        "seed": seed,
        "dataset": cfg["dataset_name"],
        "status": "success",
        "primary_metric": opt.get("primary_metric"),
        "metric_direction": opt.get("metric_direction"),
        # `best_value` to rekord SAMEJ PĘTLI — zostawiony bez zmian, żeby dynamika
        # była porównywalna z przebiegami bez sondy. `best_overall` to uczciwa liczba
        # do raportowania: bez tego zdarzało się raportować wynik gorszy od zmierzonego
        # przez sondę kwadrans wcześniej (cmc seed0: pętla 0,5349 vs sonda 0,5499).
        "best_value": max(history) if history else None,
        "portfolio_best": portfolio_best,
        "best_overall": max([v for v in (max(history) if history else None, portfolio_best)
                             if v is not None], default=None),
        "contract_compliance": contract_compliance,
        "contract_checked": len(trials),
        "loop_gain_over_portfolio": (
            round(max(history) - portfolio_best, 6)
            if history and portfolio_best is not None else None),
        "final_value": history[-1] if history else None,
        "accuracy": metrics.get("accuracy"),
        "precision": metrics.get("precision"),
        "recall": metrics.get("recall"),
        "f1_score": metrics.get("f1_score"),
        "roc_auc": metrics.get("roc_auc"),
        # Protokol 6:2:2: wynik na zbiorze testowym, dotknietym raz. Trzymany osobno od
        # metryk selekcji, zeby nie dalo sie ich pomylic w analizie. ECE liczone w szablonie.
        "test_accuracy": (metrics.get("test") or {}).get("accuracy"),
        "test_f1_weighted": (metrics.get("test") or {}).get("f1_weighted"),
        "test_f1_binary": (metrics.get("test") or {}).get("f1_binary"),
        "test_roc_auc": (metrics.get("test") or {}).get("roc_auc"),
        "test_ece": (metrics.get("test") or {}).get("ece"),
        "test_n": (metrics.get("test") or {}).get("n_test"),
        "selection_minus_test": (
            round(metrics["accuracy"] - metrics["test"]["accuracy"], 6)
            if metrics.get("accuracy") is not None
            and (metrics.get("test") or {}).get("accuracy") is not None else None),
        "iterations": final_state.get("iteration_count", 0),
        "successful_executions": successes,
        "failed_executions": failures,
        "value_history": history,
        "total_tokens": final_state.get("total_tokens", 0),
        "execution_time": str(final_state.get("execution_time", "")),
    }


def llm_manifest() -> dict:
    """Co faktycznie generuje kod: do manifestu przebiegu i do decyzji o platnym API."""
    import subprocess

    from mlagents import llm, llm_budget
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                text=True, cwd=Path(__file__).resolve().parents[1]).stdout.strip()
    except OSError:
        commit = ""
    return {
        # obraz Dockera nie ma .git; wersje kodu niesie MLAGENTS_GIT_COMMIT z Dockerfile
        "git_commit": os.getenv("GIT_COMMIT") or os.getenv("MLAGENTS_GIT_COMMIT") or commit or "unknown",
        "code_generator": llm.describe("code_generator_agent"),
        "temperature_applied": llm.temperature_applied("code_generator_agent"),
        "paid_roles": llm.paid_roles(),
        "env": {k: os.getenv(k) for k in ("LLM_PROVIDER", "LLM_MODEL", "LLM_THINKING", "LLM_EFFORT",
                                          "LOCAL_REASONING_EFFORT", "LOCAL_CHAT_TEMPLATE_KWARGS",
                                          "OLLAMA_BASE_URL", "MLAGENTS_LOCAL_ONLY",
                                          # rdzenie dla kodu z modelu: n_jobs=-1 bierze LOKY_MAX_CPU_COUNT
                                          "LOKY_MAX_CPU_COUNT", "OMP_NUM_THREADS",
                                          "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
        "cpu_count": os.cpu_count(),
        "budget_usd": llm_budget.budget_usd(),
        "spent_usd": llm_budget.spent_usd(),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", default=DEFAULT_SUITE, choices=sorted(SUITES))
    ap.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    ap.add_argument("--arms", nargs="+", default=["thompson", "lints"], choices=sorted(ARMS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--max-iterations", type=int, default=25)
    ap.add_argument("--validation", choices=["threshold", "llm"], default="threshold",
                    help="threshold = status z progu bez LLM (domyslnie); llm = ocena tekstowa")
    ap.add_argument("--protocol", choices=["cv10", "holdout622"], default="cv10",
                    help="cv10 = 10-fold po calym zbiorze (domyslny). holdout622 = zbior "
                         "testowy 20%% odlozony i dotykany raz, wybor przez 4-fold po "
                         "pozostalych 80%% - protokol z plan_porownania.md rozdz. 3")
    ap.add_argument("--split-seed", type=int, default=42,
                    help="ziarno podzialu na zbior testowy w protokole holdout622; "
                         "ROZNE od ziarna sterownika, bo to osobne zrodlo zmiennosci")
    ap.add_argument("--cap-target", action="store_true",
                    help="przytnij cel do oszacowania sufitu zbioru (przesiew + margines), "
                         "gdy go przekracza. Domyslnie tylko raport - docs/czytaj/08_teoria.md §13")
    ap.add_argument("--eta", type=float, default=None,
                    help="podloga eksploracji: z prawdopodobienstwem eta wybor jednostajny "
                         "z A(D). Domyslnie 0,10 (mlagents/control/thompson.ETA); 0 = czysty "
                         "Thompson bez gwarancji zbieznosci - docs/czytaj/08_teoria.md §12")
    ap.add_argument("--mask", choices=["full", "feasibility_only", "off"], default="full",
                    help="maska akcji: full = wszystkie reguly (domyslnie); feasibility_only = "
                         "tylko wlasnosc zbioru i modelu, bez regul z dziennika, ktore lamaly (Z1) - "
                         "tryb badan zbieznosci; off = bez maski. docs/czytaj/15, zadanie 0.3")
    ap.add_argument("--generator-temperature", type=float, default=0.0,
                    help="temperatura generatora kodu; domyslnie 0,0 jak dotad. Parametr badania "
                         "K1a: typ kanalu F0 moze byc artefaktem dekodowania zachlannego (dok. 14 §8)")
    ap.add_argument("--bernoulli", action="store_true",
                    help="aktualizacje Thompsona jako proby Bernoulliego z nagrody w [0,1] - "
                         "zalozenie cytowanej teorii (Agrawal-Goyal); docs/czytaj/15, zadanie 0.4")
    ap.add_argument("--coverage", action="store_true",
                    help="wlacz faze pokrycia (kazda akcja raz). Domyslnie wylaczona: "
                         "koszt deterministyczny, w replayie remis z czystym TS - teoria.md §9")
    ap.add_argument("--prior", choices=["flat", "log", "llm"], default="flat",
                    help="log = Beta-priory per akcja z dziennika przebiegow (mlagents/control/priors.json)")
    ap.add_argument("--enforce-contract", action="store_true",
                    help="kontrakt niespelniony -> informacja zwrotna i ponowna generacja (do 2 prob)")
    ap.add_argument("--history-ensemble", action="store_true",
                    help="licz zbior z historii takze dla ramion narzedziowych")
    ap.add_argument("--skip-history-ensemble", action="store_true",
                    help="nie licz zbioru z historii iteracji po przebiegu")
    ap.add_argument("--skip-report-eval", action="store_true",
                    help="pomin ocene koncowego pipeline'u na foldach raportowych (tylko do testow)")
    ap.add_argument("--reward", choices=["headroom", "tanh", "legacy", "paired", "paired_ei"],
                    default="paired_ei",
                    help="funkcja nagrody kontrolera. paired_ei (domyslna) = sparowana obcieta "
                         "od dolu, posterior estymuje Expected Improvement - docs/czytaj/08_teoria.md §9")
    ap.add_argument("--portfolio", choices=["off", "models", "models_scalers"], default="models",
                    help="sonda portfelowa przed pętlą: wyłączona / 6 modeli / modele x skalery")
    ap.add_argument("--out", default=None, help="katalog wyników (domyślnie z sygnaturą czasu)")
    ap.add_argument("--tag", default=None,
                    help="sufiks pliku runs (runs_<tag>.jsonl) — pozwala puszczać wiele procesów równolegle "
                         "do jednego katalogu bez nadpisywania się")
    ap.add_argument("--dry-run", action="store_true", help="policz metacechy i wypisz plan, nic nie uruchamiaj")
    ap.add_argument("--no-stop", action="store_true",
                    help="osiagniecie celu nie konczy przebiegu: zawsze --max-iterations iteracji "
                         "(pomiar zgodnosci i poprawy wykonawcy; tau odczytac z value_history)")
    ap.add_argument("--execution-timeout", type=int, default=EXECUTION_TIMEOUT,
                    help="sekundy na jedno wykonanie wygenerowanego kodu (przekroczenie = blad iteracji)")
    ap.add_argument("--snapshot-states", action="store_true",
                    help="zapisuj stan na wejsciu generatora w kazdej iteracji (powtorki, Z3/K1a)")
    ap.add_argument("--executor-fixes", action="store_true",
                    help="poprawki wykonawcy z 1.11.2026: strojenie w zagniezdzonej CV, start od "
                         "najlepszego punktu sondy, proby tej samej akcji wobec lidera w prompcie")
    ap.add_argument("--allow-paid", action="store_true",
                    help="pozwol na platnego dostawce (Anthropic wymaga tez MLAGENTS_BUDGET_USD)")
    args = ap.parse_args()

    out_dir = Path(args.out) if args.out else STUDY_DIR / datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_file = out_dir / (f"runs_{args.tag}.jsonl" if args.tag else "runs.jsonl")

    suite_dir = SUITES[args.suite]
    configs = {name: load_config(suite_dir, name) for name in args.datasets}

    print("=" * 70)
    print("BADANIE KONTROLERÓW PĘTLI POPRAWY")
    print("=" * 70)
    print(f"  zestaw : {args.suite}")
    print(f"  zbiory : {', '.join(args.datasets)}")
    print(f"  ramiona: {', '.join(args.arms)}")
    print(f"  seedy  : {args.seeds}")
    print(f"  budżet : {args.max_iterations} iteracji/przebieg")
    print(f"  wyjście: {out_dir}")
    print(f"  łącznie: {len(args.arms) * len(args.seeds) * len(args.datasets)} przebiegów")

    manifest = llm_manifest()
    print(f"  model  : {manifest['code_generator']}  (temperatura działa: "
          f"{manifest['temperature_applied']})")
    if manifest["paid_roles"]:
        print(f"  PŁATNE : {manifest['paid_roles']}  limit {manifest['budget_usd']} $, "
              f"wydano dotąd {manifest['spent_usd']:.4f} $")
        if not args.allow_paid and not args.dry_run:
            raise SystemExit("Role poszłyby do płatnego API. Uruchom z --allow-paid świadomie.")
    if not manifest["temperature_applied"] and args.generator_temperature != 0.0:
        print("  UWAGA  : --generator-temperature nie trafi do modelu (dostawca jej nie przyjmuje)")
    manifest.update({"argv": sys.argv[1:], "started": datetime.now().isoformat(timespec="seconds")})
    with open(out_dir / "manifest.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(manifest, ensure_ascii=False) + "\n")

    print("\n--- metacechy zbiorów (kontekst dla kontrolerów kontekstowych) ---")
    metas = {}
    for name, cfg in configs.items():
        df = pd.read_csv(cfg["_dataset_path"])
        metas[name] = extract_meta_features(df, cfg.get("target_column"))
        print(f"  {name:20} " + "  ".join(f"{k}={v:.3f}" for k, v in metas[name].items()))
    (out_dir / "meta_features.json").write_text(json.dumps(metas, indent=2), encoding="utf-8")

    if args.dry_run:
        print("\n--dry-run: nic nie uruchamiam.")
        return

    done = set()
    if runs_file.exists():
        for line in runs_file.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
                done.add((r["arm"], r["seed"], r["dataset"]))
            except Exception:
                pass
        if done:
            print(f"\nWznawiam: {len(done)} przebiegów już zapisanych, zostaną pominięte.")

    total = len(args.arms) * len(args.seeds) * len(args.datasets)
    n = 0
    for arm in args.arms:
        controller, shared = ARMS[arm]
        for seed in args.seeds:
            # stan dzielony między zbiorami tylko w ramionach oznaczonych jako shared
            carried_state = None
            state_path = out_dir / "controller_states" / f"{arm}_seed{seed}.json"
            state_path.parent.mkdir(parents=True, exist_ok=True)
            if shared and state_path.exists():
                carried_state = json.loads(state_path.read_text(encoding="utf-8"))

            for name in args.datasets:
                n += 1
                cfg = configs[name]
                if (arm, seed, cfg["dataset_name"]) in done:
                    print(f"\n[{n}/{total}] POMIJAM {arm} seed={seed} {name} (już jest)")
                    continue

                solutions_dir = out_dir / "solutions" / f"{arm}_seed{seed}"
                print(f"\n{'=' * 70}\n[{n}/{total}] {arm} | seed={seed} | {name}\n{'=' * 70}", flush=True)

                try:
                    state = build_state(cfg, metas[name], controller, seed,
                                        carried_state if shared else None,
                                        solutions_dir, args.max_iterations,
                                        enable_portfolio=args.portfolio != "off",
                                        portfolio_with_scalers=args.portfolio == "models_scalers",
                                        reward_fn=args.reward,
                                        expansion_mode=EXPANSION_BY_ARM.get(arm, "off"),
                                        enforce_contract=args.enforce_contract,
                                        controller_prior=args.prior,
                                        validation_mode=args.validation,
                                        action_coverage=args.coverage, eta=args.eta,
                                        bernoulli=args.bernoulli, mask_mode=args.mask,
                                        generator_temperature=args.generator_temperature,
                                        ignore_stop_target=args.no_stop,
                                        cap_target=args.cap_target, protocol=args.protocol,
                                        execution_timeout=args.execution_timeout,
                                        split_seed=args.split_seed,
                                        executor_fixes=args.executor_fixes,
                                        snapshot_states=args.snapshot_states)
                    graph = (create_surrogate_workflow() if arm.startswith("surrogate")
                             else create_ml_workflow(generator="tools" if arm.endswith("_tools") else "prompt"))  # noqa: E501
                    final_state = graph.invoke(state, {"recursion_limit": 400})
                    record = summarize(final_state, cfg, arm, seed)

                    # Ocena raportowa na foldach NIEUZYWANYCH do selekcji. best_value pochodzi
                    # z foldow seed=42, po ktorych system wybieral - to zawyza o ok. +0,004
                    # i wystarcza, zeby odwrocic najblizsze porownania z baseline'ami.
                    best = final_state.get("current_best_solution") or {}
                    code = best.get("generated_code")
                    if code and not args.skip_report_eval:
                        try:
                            # Ramie surogatowe przekazuje kod SPRZED szablonu (szablon naklada
                            # wykonawca) - bez tego kroku ocena raportowa padala na braku
                            # kanonicznej linii walidacji i SMAC mial tylko foldy selekcyjne.
                            if CANONICAL_PROTOCOL_MARKER not in code:
                                code, _ = enforce_evaluation_protocol(code, n_splits=10, seed=42)
                            rep = report_eval(code, cfg["_dataset_path"],
                                              time_limit=max(REPORT_TIME_LIMIT, args.execution_timeout))
                            record.update({k: v for k, v in rep.items() if k != "report_scores"})
                            if rep["report_mean"] is None:
                                print("--> raport (5 seedow): zaden seed sie nie wykonal")
                            else:
                                print(f"--> raport (5 seedow): {rep['report_mean']:.4f} "
                                      f"+/-{rep['report_std']:.4f} n={rep['report_n']}  "
                                      f"(selekcja {record.get('best_value')})")
                        except Exception as exc:
                            print(f"--> ocena raportowa pominieta: {type(exc).__name__}: {exc}")

                    # Zbior z historii: deterministyczny krok po petli, te same foldy raportowe.
                    # Mierzy, czy iteracje wnosza roznorodnosc, ktorej sam rekord nie pokazuje.
                    # Zbior z historii: 30 pomiarow dalo 0 +/- szum, a dla ramion narzedziowych
                    # (wrappery z zagniezdzona CV) liczyl sie 40-60 min. Domyslnie tylko dla
                    # ramion promptowych/surogatowych; --history-ensemble wlacza wszedzie.
                    if (code and not args.skip_report_eval and not args.skip_history_ensemble
                            and (args.history_ensemble or not arm.endswith("_tools"))):
                        try:
                            # najwyzej 10 najlepszych czlonow: pelna historia (30 iteracji)
                            # liczyla sie 40+ min na steel i wydluzala studium 2x
                            members = collect_members(solutions_dir / cfg["dataset_name"])[:10]
                            if len(members) >= 2:
                                ens = ensemble_summary(ensemble_evaluate(
                                    members, Path(cfg["_dataset_path"]), 3, REPORT_SEEDS, 900), 3)
                                if ens:
                                    record.update({
                                        "ensemble_members": ens["n_members"],
                                        "ensemble_top3_report": ens["top3"],
                                        "ensemble_all_report": ens["all"],
                                        "ensemble_gain_top3": ens["gain_topk"],
                                        "ensemble_gain_all": ens["gain_all"],
                                    })
                                    print(f"--> zbior z historii ({ens['n_members']} czlonow): "
                                          f"top3 {ens['top3']:.4f} ({ens['gain_topk']:+.4f})  "
                                          f"all {ens['all']:.4f} ({ens['gain_all']:+.4f})")
                        except Exception as exc:
                            print(f"--> zbior z historii pominiety: {type(exc).__name__}: {exc}")

                    if shared:
                        carried_state = final_state.get("controller_state")
                        if carried_state:
                            state_path.write_text(json.dumps(carried_state), encoding="utf-8")

                except Exception as e:
                    print(f"BŁĄD: {e}")
                    traceback.print_exc()
                    record = {"arm": arm, "seed": seed, "dataset": cfg["dataset_name"],
                              "status": "error", "error": str(e)}

                with open(runs_file, "a", encoding="utf-8") as f:
                    f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
                print(f"--> zapisano: {record.get('status')} best={record.get('best_value')}", flush=True)

    print(f"\n{'=' * 70}\nKONIEC. Wyniki: {runs_file}")


if __name__ == "__main__":
    main()
