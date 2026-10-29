from mlagents.llm import get_llm
import json
import math
import os
from mlagents.utils.metric_utils import get_best_value_from_history, get_previous_value_from_history
import time
from datetime import datetime, timedelta

import numpy as np

from mlagents.control import build_context, get_controller
from mlagents.control.reward import DEFAULT_REWARD, get_reward_fn, reward_scale
from mlagents.control.base import STRATEGIES
from mlagents.control.strategy_contract import available_strategies
from mlagents.utils.extract_text import get_generated_code_from_messages
from mlagents.state import MLState, ImprovementMessage, SolutionSnapshot
from mlagents.utils.extract_text import extract_algorithm_from_code, get_execution_results_from_messages

# Kontroler żyje w stanie (controller_state) — bez globalnego singletona.
# Nazwę kontrolera wybiera się przez state["controller_name"] (domyślnie thompson,
# czyli zachowanie identyczne z pracą mgr).
DEFAULT_CONTROLLER = "thompson"


def compute_run_state(state: MLState, messages: list, solution_history: list,
                      best_value: float, last_delta: float) -> dict:
    """Cechy stanu przebiegu — zmienna część kontekstu dla kontrolerów kontekstowych."""
    max_iterations = max(state.get("max_iterations", 3), 1)
    current_iteration = state.get("iteration_count", 0)

    executions = failures = 0
    for m in messages:
        data = m.additional_kwargs if hasattr(m, "additional_kwargs") else (m if isinstance(m, dict) else {})
        if data.get("type") == "code_execution":
            executions += 1
            if data.get("execution_status") == "error":
                failures += 1

    # plateau = ile ostatnich rozwiązań z rzędu nie pobiło rekordu
    plateau = 0
    best_so_far = None
    for snap in solution_history:
        v = snap.get("accuracy", 0)
        if best_so_far is None or v > best_so_far:
            best_so_far = v
            plateau = 0
        else:
            plateau += 1

    return {
        "progress": min(current_iteration / max_iterations, 1.0),
        "best_value": float(np.clip(best_value, 0.0, 1.0)),
        "last_delta": float(np.clip(last_delta, -1.0, 1.0)),
        "plateau": min(plateau / max_iterations, 1.0),
        "fail_rate": (failures / executions) if executions else 0.0,
    }


def _policz_kolumny_tekstowe(state) -> int | None:
    """Liczba kolumn nienumerycznych wsrod CECH (bez kolumny celu), z pliku danych.

    Potrzebna, gdy dataset_meta nie dotarlo do stanu - patrz wywolanie
    available_strategies. Zwraca None, gdy pliku nie ma albo nie da sie go odczytac;
    wtedy maska zachowuje sie jak dotad.
    """
    sciezka = state.get("data_file_path")
    if not sciezka:
        return None
    try:
        import pandas as pd
        df = pd.read_csv(sciezka, nrows=500)
    except Exception:
        return None
    cel = state.get("target_column") or state.get("target_variable") or df.columns[-1]
    cechy = [c for c in df.columns if c != cel]
    return int(sum(1 for c in cechy if df[c].dtype == object))


def log_strategy_decision(state: MLState, record: dict) -> None:
    """Dopisuje decyzję kontrolera do strategy_log.jsonl obok metryk iteracji.

    Bez tego nie da się odtworzyć, którą strategię wybrano w której iteracji —
    czego wymaga analiza jakościowa polityki kontrolera.
    """
    base_dir = state.get("solutions_base_dir")
    if not base_dir:
        return
    name = state.get("dataset_name") or os.path.basename(
        state.get("data_file_path", "unknown")).replace(".csv", "")
    out_dir = os.path.join(base_dir, name)
    try:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "strategy_log.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception as e:
        print(f"Nie udało się zapisać strategy_log: {e}")


def improvement_agent_node(state: MLState) -> MLState:
    print(state.get('execution_time'))
    print(state.get('total_tokens'))
    time.sleep(3)
    start = time.time()
    #llm = get_llm("improvement_agent")

    #validation_results = get_validation_results_from_messages(state.get("messages", []))
    execution_results = get_execution_results_from_messages(state.get("messages", []))

    current_iteration = state.get("iteration_count", 0)
    max_iterations = state.get("max_iterations", 3)
    #improvement_history = state.get("improvement_history", [])
    solution_history = state.get("solution_history", [])
    current_best = state.get("current_best_solution")
    messages = state.get("messages", [])
    focus_count = count_focus_attempts(messages)
    print(f"Focus count: {focus_count}")

    opt_config = state.get("optimization_config", {})
    primary_metric = opt_config.get("primary_metric", "accuracy")
    metric_direction = opt_config.get("metric_direction", "maximize")

    model_metrics = execution_results.get("model_metrics", {})
    primary_metric_normalized = primary_metric.replace(" ", "_")
    _raw = model_metrics.get(primary_metric) or model_metrics.get(primary_metric_normalized)
    # Brak metryki oznacza, że kod się nie wykonał — a to wina generatora, nie strategii.
    # Wcześniej podstawiano tu 0, przez co strategia dostawała nagrodę -1 za awarię kodu
    # (16,3% wszystkich nagród w zmierzonym przebiegu). Taką iterację pomijamy w uczeniu.
    metrics_missing = _raw is None
    current_value = float(_raw) if _raw is not None else 0.0

    print(f"=== IMPROVEMENT: Optimizing {primary_metric} ({metric_direction}) ===")

    controller_name = state.get("controller_name", DEFAULT_CONTROLLER)
    controller_seed = state.get("controller_seed")
    saved_state = state.get("controller_state") or state.get("bandit_state")
    # Kontroler powstaje od nowa w każdej iteracji, więc ziarno MUSI zależeć od numeru
    # iteracji. Inaczej generator losowy startuje z tej samej wartości i przy niezmienionym
    # posteriorze wybór jest identyczny za każdym razem — kontroler przestaje eksplorować.
    _seed = None if controller_seed is None else int(controller_seed) * 10_000 + current_iteration
    strategy_bandit = get_controller(controller_name, seed=_seed, state=saved_state,
                                     coverage=state.get("action_coverage", False),
                                     reward_scale=reward_scale(state.get("reward_fn")),
                                     eta=state.get("eta"),
                                     bernoulli=bool(state.get("bernoulli_updates")))
    print(f"=== KONTROLER: {controller_name} (seed={controller_seed}, kontekstowy={strategy_bandit.contextual}) ===")
    # Prior z dziennika przebiegow (docs/czytaj/08_teoria.md, plan A3): tylko przy pierwszym utworzeniu
    # kontrolera w przebiegu (brak zapisanego stanu). Kontekst = rodzina modelu lidera.
    if not saved_state and state.get("controller_prior") == "llm":
        # Prior od LLM-a z profilu zbioru: jedno wywolanie na przebieg, tylko przy starcie.
        # Formalnie to nadal prior Beta, wiec gwarancje sterownika zostaja (docs/czytaj/08_teoria.md).
        try:
            from mlagents.control.llm_prior import ask_llm_prior
            from mlagents.meta.profile import dataset_profile
            prof = dataset_profile(state["data_file_path"],
                                   (state.get("target_analysis") or {}).get("target_variable")
                                   or state.get("target_column"),
                                   state.get("dataset_description", ""))
            _best = state.get("current_best_solution") or {}
            prior, why = ask_llm_prior(prof, list(strategy_bandit.strategies),
                                       _best.get("generated_code", ""),
                                       get_llm("improvement_agent"),
                                       metrics=_best.get("model_metrics") or {},
                                       value=_best.get("accuracy"))
            strategy_bandit.apply_prior(prior)
            best3 = sorted(prior, key=lambda a: -prior[a][0])[:3]
            print(f"=== PRIOR od LLM: najwyzej {best3} — {why} ===")
        except Exception as exc:
            print(f"=== PRIOR od LLM pominiety: {type(exc).__name__}: {str(exc)[:110]} ===")

    if not saved_state and state.get("controller_prior") == "log":
        try:
            import json as _json
            from pathlib import Path as _Path
            from mlagents.control.strategy_contract import model_family
            priors = _json.loads((_Path(__file__).resolve().parents[1] / "control" / "priors.json").read_text())
            best_code = ((state.get("current_best_solution") or {}).get("generated_code") or "")
            fam = model_family(best_code)
            ctx = "tree" if fam == "drzewiasty" else "scale_sensitive" if fam == "wrazliwy_na_skale" else "all"
            strategy_bandit.apply_prior(priors.get(ctx) or priors.get("all") or {})
            print(f"=== PRIOR z dziennika: kontekst '{ctx}', {len(priors.get(ctx) or {})} akcji ===")
        except Exception as exc:
            print(f"=== PRIOR pominiety: {type(exc).__name__}: {exc} ===")

    # Kontekst: metacechy zbioru (stałe w przebiegu) + stan przebiegu (zmienny co iterację).
    best_for_ctx = get_best_value_from_history(solution_history, metric_direction)
    # last_delta musi mierzyć zmianę wzgl. POPRZEDNIEGO rekordu — inaczej, jak w nagrodzie,
    # byłoby zawsze <= 0 i cecha nie niosłaby żadnej informacji.
    _prior = solution_history[:-1] if len(solution_history) > 1 else []
    _best_prior = get_best_value_from_history(_prior, metric_direction) if _prior else current_value
    run_state_now = compute_run_state(state, messages, solution_history, best_for_ctx,
                                      current_value - _best_prior)
    context_now = build_context(state.get("dataset_meta"), run_state_now)

    if current_iteration >= max_iterations:
        improvement_message = ImprovementMessage(
            role="assistant",
            content=f"Maximum iterations ({max_iterations}) reached. Stopping improvement attempts.",
            type="improvement",
            improvement_plan="Maximum iteration limit reached",
            root_cause_analysis="Could not achieve satisfactory results within iteration limit",
            recommended_actions=["Manual review required"],
            restart_point="END",
            change_focus="none"
        )

        existing_messages = state.get("messages", [])
        end = time.time()
        return create_return_state(state, existing_messages + [improvement_message], solution_history, current_best, response=None, duration=end-start, bandit=strategy_bandit)

    # Warunki wstępne: strategia, która na tym zbiorze nie ma prawa nic zmienić,
    # nie trafia do puli wyboru. Na 269 zapisanych decyzjach 29% naruszało warunek,
    # a ich skuteczność była 1,8x niższa od pozostałych.
    _dm = state.get("dataset_meta") or {}
    try:
        # zwraca słownik z kluczami generated_code / pipeline_code / model_code
        _kod = (get_generated_code_from_messages(messages) or {}).get("generated_code", "") or ""
    except Exception:
        _kod = ""
    # Maska zawodzila OTWARCIEM: bez metacech n_text_columns jest None, a blocking_reason
    # spadal na domyslne pct_categorical = 1,0 i przepuszczal encoding_method. Zamiast
    # zakladac, liczymy te jedna liczbe z pliku (naglowek + probka, ulamek sekundy).
    _n_text = _dm.get("n_text_columns")
    if _n_text is None:
        _n_text = _policz_kolumny_tekstowe(state)
    dozwolone, blokady = available_strategies(STRATEGIES, _dm, _kod, _n_text,
                                              trial_log=state.get("trial_log"),
                                              mask=state.get("mask_mode") or "full")
    if blokady:
        for _s, _p in blokady.items():
            print(f"  ZABLOKOWANA {_s}: {_p}")
    print(f"  dozwolone strategie: {dozwolone}")

    next_strategy = strategy_bandit.select(context_now, allowed=dozwolone)

    if current_iteration > 0:
        # POPRAWKA: validation_agent dopisuje bieżącą iterację do solution_history ZANIM
        # tu trafimy, więc get_best_value_from_history(solution_history) zawierało current
        # i delta wychodziła zawsze <= 0. Skutek: bonusy za rekord i za duży skok były
        # martwym kodem, a każda poprawa dostawała karę za stagnację (-0.25). Rekord
        # liczymy z historii BEZ bieżącej iteracji.
        prior_history = solution_history[:-1] if len(solution_history) > 1 else []
        best_value = get_best_value_from_history(prior_history, metric_direction) if prior_history else current_value
        previous_value = get_previous_value_from_history(solution_history)

        executed_strategy = state.get("change_focus")
        times_used = focus_count.get(executed_strategy, 0)

        # Zmiana bez efektu. Wynik bitowo identyczny z wcześniejszą iteracją oznacza,
        # że nowy pipeline jest matematycznie równoważny któremuś z poprzednich —
        # odcisk konfiguracji tego nie wykryje, bo komponenty faktycznie się różnią.
        # Zmierzony przypadek: MinMaxScaler wstawiony PRZED StandardScaler w tym samym
        # pipelinie. Obie transformacje są afiniczne per kolumnę, więc standaryzacja
        # kasuje wcześniejsze przeskalowanie i wynik nie zmienia się na żadnym miejscu
        # po przecinku. Bez tej informacji pętla powtarza taką zmianę w kółko.
        no_op_notes = list(state.get("no_op_notes") or [])
        if not metrics_missing and len(solution_history) > 1:
            for idx, snap in enumerate(solution_history[:-1]):
                earlier = snap.get("accuracy")
                if earlier is not None and abs(float(earlier) - current_value) < 1e-12:
                    note = (f"iteracja {current_iteration} (strategia {executed_strategy}) "
                            f"dała wynik identyczny z iteracją {idx} — {current_value:.6f}. "
                            f"Zmiana była matematycznie bez efektu")
                    print(f"ZMIANA BEZ EFEKTU: {note}")
                    no_op_notes.append(note)
                    break

        reward_name = state.get("reward_fn", DEFAULT_REWARD)
        if metrics_missing:
            print(f"POMIJAM uczenie: brak metryk (kod się nie wykonał) — "
                  f"strategia {executed_strategy} nie jest za to karana")
        # Historia znana W MOMENCIE DECYZJI (bez bieżącej iteracji) — wariant `tanh`
        # skaluje przyrost jej odchyleniem, więc musi to być odchylenie narastające,
        # a nie policzone z całego przebiegu.
        history_values = [s.get("accuracy") for s in prior_history
                          if isinstance(s.get("accuracy"), (int, float))]

        # wektory foldow biezacej iteracji i lidera SPRZED niej - dla nagrody sparowanej
        def _folds(snap):
            f = ((snap or {}).get("model_metrics") or {}).get("folds") or []
            return [x.get("accuracy") for x in f] if f and all("accuracy" in x for x in f) else None
        best_snap = max(prior_history, key=lambda s: s.get("accuracy", 0)) if prior_history else None
        # Wektory foldow potrzebuja OBA warianty sparowane. Bez tego paired_ei spada do tanh
        # i tracimy redukcje wariancji 2 sigma^2 (1-rho)/n, czyli caly powod jego istnienia.
        # Zmierzone na przebiegach 20260926_181734 i _200345: kazda nagroda miala wariant
        # 'paired->tanh (brak foldow)->ei', bo warunek sprawdzal tylko "paired".
        reward_kwargs = {}
        if reward_name in ("paired", "paired_ei"):
            reward_kwargs = {"current_folds": _folds(solution_history[-1] if solution_history else None),
                             "best_folds": _folds(best_snap)}
        reward, detale = get_reward_fn(reward_name)(
            current=current_value, best_before=best_value, previous=previous_value,
            metric_direction=metric_direction, times_used=times_used,
            history=history_values, **reward_kwargs)
        relative_change = detale.get("relative_change_pct", 100.0 * detale.get("raw", 0.0))

        print(f"NAGRODA ({reward_name}) dla {executed_strategy}: {reward:+.3f}")
        print(f"  wynik={current_value:.4f}  rekord_przed={best_value:.4f}  "
              f"poprzedni={previous_value:.4f}  kierunek={metric_direction}")
        print(f"  szczegoly: {detale}")


        prev_context = state.get("last_context")
        prev_context = np.array(prev_context, dtype=float) if prev_context else context_now
        # Zgodnosc wykonania: kontrakt z ostatniego wpisu dziennika prob. Gdy akcja NIE zostala
        # zrealizowana, o jej jakosci nie dowiedzielismy sie niczego - dowiedzielismy sie
        # o wykonawcy (docs/czytaj/08_teoria.md §3, §15). Karanie jakosci za awarie wykonawcy zaniza
        # posterior najlepszej akcji: zmierzone 7 x beta+=1 dla 'ensemble' na przebiegu
        # 20260926_200345, srednia posteriora 0,25 zamiast 0,87.
        _ostatni = (state.get("trial_log") or [{}])[-1]
        _contract_ok = _ostatni.get("contract_ok")
        _zrealizowana = _contract_ok is not False          # None = brak kontraktu dla tej akcji
        if hasattr(strategy_bandit, "update_compliance"):
            strategy_bandit.update_compliance(executed_strategy, _zrealizowana)
        if not metrics_missing and _zrealizowana:
            strategy_bandit.update(executed_strategy, reward, prev_context)
            print(f"Zaktualizowano kontroler: {executed_strategy} nagrodą {reward:.3f}")
        elif not metrics_missing:
            print(f"POMIJAM uczenie jakości: kontrakt dla {executed_strategy} niespełniony — "
                  f"nagroda {reward:+.3f} nie jest jej przypisywana, rośnie tylko licznik "
                  f"niezgodności wykonania")

        state["no_op_notes"] = no_op_notes

        log_strategy_decision(state, {
            "iteration": current_iteration,
            "controller": controller_name,
            "seed": controller_seed,
            "reward_fn": reward_name,
            "executed_strategy": executed_strategy,
            "reward": round(float(reward), 4),
            "metrics_missing": bool(metrics_missing),
            "primary_metric": primary_metric,
            "current_value": round(float(current_value), 6),
            "best_value": round(float(best_value), 6),
            "relative_change_pct": round(float(relative_change), 4),
            "run_state": run_state_now,
            "context": [round(float(v), 6) for v in prev_context],
        })

    improvement_message = ImprovementMessage(
        role="assistant",
        content=f"Bandit selected strategy: {next_strategy}",
        type="improvement",
        improvement_plan=f"Selected {next_strategy} using Thompson Sampling",
        root_cause_analysis=f"Bandit algorithm chose {next_strategy} based on historical performance",
        recommended_actions=[f"Execute {next_strategy} strategy"],
        restart_point=get_restart_point_for_strategy(next_strategy),
        change_focus=next_strategy
    )

    log_strategy_decision(state, {
        "iteration": current_iteration,
        "controller": controller_name,
        "seed": controller_seed,
        "selected_strategy": next_strategy,
        "mask_mode": state.get("mask_mode") or "full",
        "dozwolone": dozwolone,
        "zablokowane": blokady,
        "run_state": run_state_now,
        "context": [round(float(v), 6) for v in context_now],
    })

    existing_messages = state.get("messages", [])
    end = time.time()
    return create_return_state(state, existing_messages + [improvement_message], solution_history, current_best,
                               response=None, duration=end-start, change_focus=next_strategy,
                               bandit=strategy_bandit, last_context=context_now)


def create_solution_snapshot(state: MLState, iteration: int, accuracy: float,
                             execution_results: dict) -> SolutionSnapshot:
    generated_code = ""
    messages = state.get("messages", [])

    for message in reversed(messages):
        msg_data = None
        if hasattr(message, 'additional_kwargs'):
            msg_data = message.additional_kwargs
        elif isinstance(message, dict):
            msg_data = message

        if msg_data and msg_data.get("type") == "code_generation":
            generated_code = msg_data.get("generated_code", "")
            break

    return SolutionSnapshot(
        iteration=iteration,
        accuracy=accuracy,
        model_metrics=execution_results.get("model_metrics", {}),
        data_analysis=state.get("data_analysis", {}),
        target_analysis=state.get("target_analysis", {}),
        feature_engineering=state.get("feature_engineering", {}),
        generated_code=generated_code,
        status="success" if accuracy > 0 else "failed",
        timestamp=datetime.now().isoformat()
    )


def build_solution_history_context(solution_history: list, current_best: SolutionSnapshot, current_accuracy: float) -> str:
    if not solution_history:
        return "No previous solutions to compare with. This is the first iteration."

    context_parts = []
    context_parts.append("SOLUTION PERFORMANCE HISTORY:")

    for solution in solution_history:
        status_marker = "BEST" if current_best and solution['iteration'] == current_best['iteration'] else "    "
        context_parts.append(
            f"{status_marker} Iteration {solution['iteration']}: {solution['accuracy']:.3f} accuracy - {solution['status']}")

    if current_best:
        context_parts.append(f"\nBEST SOLUTION SO FAR:")
        context_parts.append(f"- Accuracy: {current_best['accuracy']:.3f}")
        context_parts.append(f"- Iteration: {current_best['iteration']}")
        context_parts.append(f"- Algorithm: {extract_algorithm_from_code(current_best.get('generated_code', ''))}")

        if current_accuracy > 0:
            improvement = current_accuracy - current_best["accuracy"]
            if improvement > 0.02:
                context_parts.append(
                    f"- CURRENT RESULT: {current_accuracy:.3f} (+{improvement:.3f}) - SIGNIFICANT IMPROVEMENT!")
            elif improvement > 0:
                context_parts.append(
                    f"- CURRENT RESULT: {current_accuracy:.3f} (+{improvement:.3f}) - marginal improvement")
            elif improvement < -0.02:
                context_parts.append(
                    f"- CURRENT RESULT: {current_accuracy:.3f} ({improvement:.3f}) - SIGNIFICANT DEGRADATION")
            else:
                context_parts.append(
                    f"- CURRENT RESULT: {current_accuracy:.3f} ({improvement:.3f}) - similar performance")
    else:
        context_parts.append("\nNo successful solutions yet.")

    return "\n".join(context_parts)





def create_return_state(state: MLState, messages: list, solution_history: list, best_solution: SolutionSnapshot,
                        response, duration, improvement_history: list = None, change_focus: str = None,
                        bandit=None, last_context=None) -> MLState:
    if improvement_history is None:
        improvement_history = state.get("improvement_history", [])

    print(f"=== CREATE RETURN STATE DEBUG ===")
    print(f"Solution history length: {len(solution_history)}")
    print(f"Best solution: {best_solution.get('accuracy', 'None') if best_solution else 'None'}")
    print(f"Change focus: {change_focus}")
    print("=== END RETURN STATE DEBUG ===")
    total_tokens = 0
    if response is not None:
        total_tokens = response.usage_metadata.get('total_tokens', 0)
    return {
        "data_file_path": state["data_file_path"],
        "data_summary": state["data_summary"],
        "user_objective": state["user_objective"],
        "iteration_count": state.get("iteration_count", 0) + 1,
        "max_iterations": state.get("max_iterations", 3),
        "improvement_history": improvement_history,
        "messages": messages,
        "data_analysis": state.get("data_analysis", {}),
        "target_analysis": state.get("target_analysis", {}),
        "optimization_config": state.get("optimization_config"),
        "feature_engineering": state.get("feature_engineering", {}),
        "solution_history": solution_history,
        "current_best_solution": best_solution,
        "change_focus": change_focus,
        "execution_time": state.get("execution_time", timedelta(0)) + timedelta(seconds=duration),
        "total_tokens": state.get("total_tokens", 0) + total_tokens,
        "dataset_description": state.get("dataset_description", ""),
        "feature_importance": state.get("feature_importance", {}),
        "validation_questions": state.get("validation_questions", {}),
        "research_results": state.get("research_results", []),
        "search_validation_results": state.get("search_validation_results", {}),
        "bandit_state": bandit.to_dict() if bandit else state.get("bandit_state"),
        "reward_fn": state.get("reward_fn", DEFAULT_REWARD),
        # nowa strategia = nowy licznik prób kontraktu
        "contract_attempts": 0,
        "controller_name": state.get("controller_name", DEFAULT_CONTROLLER),
        "controller_seed": state.get("controller_seed"),
        "controller_state": bandit.to_dict() if bandit else state.get("controller_state"),
        "dataset_meta": state.get("dataset_meta"),
        "last_context": (list(last_context) if last_context is not None else state.get("last_context")),
    }


def get_validation_results_from_messages(messages) -> dict:
    for message in reversed(messages):
        msg_data = None

        if hasattr(message, 'additional_kwargs'):
            msg_data = message.additional_kwargs
        elif isinstance(message, dict):
            msg_data = message

        if msg_data and msg_data.get("type") == "validation":
            return {
                "validation_status": msg_data.get("validation_status", ""),
                "model_assessment": msg_data.get("model_assessment", ""),
                "improvement_suggestions": msg_data.get("improvement_suggestions", []),
                "performance_analysis": msg_data.get("performance_analysis", {}),
                "requirements_met": msg_data.get("requirements_met", {})
            }
    return {}

def count_focus_attempts(messages):
    focus_counts = {}
    for message in messages:
        if hasattr(message, 'additional_kwargs') and message.additional_kwargs.get("change_focus"):
            focus = message.additional_kwargs.get("change_focus", "")
            focus_counts[focus] = focus_counts.get(focus, 0) + 1
    return focus_counts


def get_previous_accuracy_from_history(solution_history):
    if len(solution_history) < 2:
        return 0
    return solution_history[-2].get('accuracy', 0)

def get_previous_strategy_from_messages(messages):
    for message in reversed(messages[:-4]):
        if hasattr(message, 'additional_kwargs') and message.additional_kwargs.get("type") == "improvement":
            return message.additional_kwargs.get("change_focus", "HYPERPARAMETERS")
    return "HYPERPARAMETERS"

def get_restart_point_for_strategy(strategy):
    mapping = {
        'HYPERPARAMETERS': 'code_generator_agent',
        'ALGORITHM_SELECTION': 'code_generator_agent',
        'feature_selection': 'feature_agent',
        'scaling_method': 'feature_agent',
        'encoding_method': 'feature_agent',
        'class_balancing': 'feature_agent',
        'derived_features': 'code_generator_agent',
        'decision_rule': 'code_generator_agent',
        'ensemble': 'code_generator_agent',
    }
    return mapping.get(strategy, 'code_generator_agent')

def get_best_accuracy_from_history(solution_history):
    if not solution_history:
        return 0

    best_accuracy = 0
    for solution in solution_history:
        accuracy = solution.get("accuracy", 0)
        if accuracy > best_accuracy:
            best_accuracy = accuracy
    return best_accuracy