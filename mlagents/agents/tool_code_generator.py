"""Generator kodu z narzędziami — pisze kod przyrostowo, nie od nowa.

Zastępuje `code_generator_agent` w ramieniu z narzędziami. Interfejs ze stanem ten sam
(ta sama wiadomość code_generation, ten sam zwracany stan), więc reszta grafu — wykonanie,
walidacja, sterownik — działa bez zmian.

Różnica jest w tym, JAK powstaje kod:

    dziś:  dostań wszystko -> oddaj caly skrypt jako string JSON
    tu:    read_code -> edit_section (jedna) -> quick_eval -> zostaje / cofnij -> commit

Zmierzone powody (audyt): 76 linii, żeby zmienić jedną; JSON pada na escapowaniu — model
lokalny 0 udanych iteracji; 43-66% powtórzonych wyników; 83% hiperparametrów skopiowanych
z przykładu. Wszystkie cztery wynikają z jednego ruchu „oddaj wszystko naraz".

Iteracja 0 zaczyna od NAJPROSTSZEGO: renderowany pipeline najlepszego wyniku sondy.
„Najprostsze najpierw, potem ulepszaj" — każda zmiana ma jedną przyczynę i tani test.
"""

import time
from datetime import timedelta

from langchain_core.messages import HumanMessage

from mlagents.agent_utils.code_generator_utils import (create_code_generation_message,
                                                      create_code_generation_return_state,
                                                      extract_section)
from mlagents.codegen.evaluation_template import enforce_evaluation_protocol
from mlagents.control.strategy_contract import check_contract, decision_context
from mlagents.agents.code_execution_agent import get_solutions_dir
from mlagents.llm import describe, generation_params, get_llm
from mlagents.state import MLState
from mlagents.surrogate.expand import resolve
from mlagents.surrogate.spec import render
from mlagents.tools.impl.eval_tools import quick_eval
from mlagents.tools.loop import run_with_tools
import mlagents.tools.impl.code_tools   # noqa: F401  (rejestracja)
import mlagents.tools.impl.data_tools   # noqa: F401
import mlagents.tools.impl.eval_tools   # noqa: F401
import mlagents.tools.impl.component_tools   # noqa: F401
import mlagents.tools.impl.analysis_tools   # noqa: F401

TOOLS = ["read_code", "edit_section", "diff_vs_best", "quick_eval", "commit",
         "inspect_column", "add_feature", "list_tried", "define_component",
         "column_meanings", "query_data", "inspect_errors"]
MAX_TOOL_CALLS = 20   # 16 + miejsce na analize bledow; koszt mierzony w tokenach, nie w wywolaniach

SYSTEM = """You improve a machine-learning pipeline INCREMENTALLY using tools.

Rules:
- Change ONE thing at a time: edit a single section, then quick_eval it.
- Keep a change only if quick_eval improved; otherwise revert by editing the section back.
- Sections DATA_SPLITTING, MODEL_TRAINING, PREDICTION are the evaluation protocol and
  cannot be edited - do not try.
- The pipeline must end with `model = ...` being an UNFITTED estimator or Pipeline that
  carries all preprocessing as its steps. Never call fit, never split data yourself.
- Do NOT copy any parameter values from examples; choose them for THIS dataset and say why.
- When quick_eval shows improvement you are satisfied with, or the budget is nearly used,
  call commit with a one-sentence note. Then stop.
- Always look at the code before editing it.
- You may derive NEW FEATURES from what the columns mean: inspect_column to see a column,
  then add_feature with an expression over X, e.g. X['credit_amount'] / X['duration'].
  A derived feature is the one thing a fixed component list cannot produce - it depends on
  what the columns mean on THIS dataset. add_feature reports the new feature's mutual
  information against the best existing one; quick_eval tells you whether it actually helps.
- list_tried shows what has already been measured this run. Never repeat a configuration
  that is already there.
- You can LOOK AT THE DATA AND AT YOUR ERRORS. column_meanings tells you what each column is
  (steel's V5 is Pixels_Areas - do not guess names). inspect_errors(true, pred) shows, for one
  confusion pair of the best solution, which features make the misclassified rows look like
  the other class. query_data runs any read-only pandas expression on df (+ y_true, y_pred,
  correct). An optimiser cannot ask "what do the 105 misclassified rows have in common?" -
  you can, and the answer is usually a derived feature or a decision rule, not a new model.
- Budget arithmetic: a stock edit costs 2 calls (edit + quick_eval); a component costs 3
  (define_component + edit + quick_eval) and is validated before the quick_eval, so a rejected
  class costs 1 call, not a wasted evaluation. Do not avoid it for budget reasons.
- The stock sklearn classes are NOT the limit. With define_component you can write your own
  transformer, sampler, classifier or DECISION RULE (a wrapper around the whole pipeline that
  turns predict_proba into labels - per-class weights or thresholds tuned on out-of-fold
  predictions of the training fold). Use it when the measurements point at something no
  stock class does: e.g. ROC-AUC far above accuracy means the model ranks well and cuts
  badly - that is a decision-rule problem, not a model problem. The class is validated on
  this dataset before you spend a quick_eval on it."""


def _baseline_code(state) -> str:
    """Najprostszy punkt startu: najlepszy pipeline z sondy, wyrenderowany."""
    target = (state.get("target_analysis") or {}).get("target_variable") or "class"
    probe = state.get("portfolio_results") or []
    spec = {"scaler": "sklearn.preprocessing.StandardScaler", "selector": None, "sampler": None,
            "model": "sklearn.linear_model.LogisticRegression"}
    if probe:
        best = max(probe, key=lambda r: r.get("accuracy", 0))
        path = resolve(best.get("model", ""))
        if path:
            spec["model"] = path
        sc = resolve(best.get("scaler", "")) if best.get("scaler") else None
        if sc:
            spec["scaler"] = sc
    code, _ = enforce_evaluation_protocol(render(spec, target))
    return code


def _contract_feedback(state) -> str:
    """Informacja zwrotna po niespelnionym kontrakcie (enforce_contract): ostatnia wiadomosc
    wykonawcy ze statusem contract_failed, jesli nie bylo po niej udanego wykonania."""
    for msg in reversed(state.get("messages") or []):
        md = msg.additional_kwargs if hasattr(msg, "additional_kwargs") else (msg if isinstance(msg, dict) else {})
        if md.get("type") == "code_execution":
            return (md.get("error_details") or "") if md.get("execution_status") in ("contract_failed", "duplicate_retry") else ""
    return ""


def _error_profile(metrics: dict) -> str:
    """Pomiary, ktore odrozniaja 'zly model' od 'zlej reguly decyzyjnej'. Bez nich warunek
    z promptu systemowego (AUC >> accuracy, slaba klasa) jest dla generatora niewidoczny -
    w 8 iteracjach na steel Sonnet ani razu nie siegnal po define_component."""
    if not metrics:
        return ""
    lines = []
    acc, auc = metrics.get("accuracy"), metrics.get("roc_auc")
    if acc is not None and auc is not None:
        lines.append(f"Error profile of the best solution: accuracy {acc:.4f}, ROC-AUC {auc:.4f}"
                     + (" - ranking is much better than labelling (a decision-rule signal)"
                        if auc - acc > 0.12 else ""))
    rec = (metrics.get("per_class") or {}).get("recall") or {}
    sup = (metrics.get("per_class") or {}).get("support") or {}
    if rec:
        worst = sorted(rec.items(), key=lambda kv: kv[1])[:3]
        lines.append("  weakest classes (recall, support): " +
                     ", ".join(f"{k}: {v:.2f} (n={sup.get(k, '?')})" for k, v in worst))
    conf = metrics.get("confusions") or []
    if conf:
        lines.append("  most confused pairs (true->pred: count): " +
                     ", ".join(f"{a}->{b}: {n}" for a, b, n in conf[:4]))
    return "\n".join(lines)


def _prompt(state, working_code: str) -> str:
    best = state.get("current_best_solution") or {}
    best_acc = best.get("accuracy")
    focus = state.get("change_focus")
    parts = [f"Objective: {state.get('user_objective', '')}"]
    if best_acc is not None:
        parts.append(f"Best result so far (10-fold, selection folds): {best_acc:.4f}")
    else:
        parts.append("No result yet. The working code is the best pipeline from the probe - "
                     "start from it and improve. inspect_errors and the y_pred/correct columns of "
                     "query_data become available after the first full evaluation (next iteration); "
                     "column_meanings and plain query_data work now.")
    if focus:
        parts.append(f"Strategy chosen by the controller for this iteration: {focus}. "
                     f"The framework checks the final code: this change must be present AND nothing "
                     f"else may change (one factor per iteration, so the controller can attribute the "
                     f"result). Other ideas you find (a feature, a model) go into the commit note - the "
                     f"controller will schedule them under their own action.")
        if focus == "derived_features":
            parts.append("This strategy means: add at least one NEW derived feature with add_feature "
                         "(inspect_column first); the contract is checked on the code.")
        elif focus == "ensemble":
            parts.append("This strategy means: combine two or more DIFFERENT model families (soft "
                         "VotingClassifier or StackingClassifier) in ALGORITHM_SELECTION; the contract "
                         "checks that an ensemble class appears.")
        elif focus == "decision_rule":
            parts.append("This strategy means: define_component with field 'decision' (a wrapper with "
                         "estimator=..., tuned on out-of-fold predict_proba inside fit) and wrap the "
                         "pipeline in HYPERPARAMETERS/ALGORITHM_SELECTION; the contract is checked on the code.")
    ctx = decision_context(state, open_list=True)
    if ctx:
        parts.append(ctx)
    feedback = _contract_feedback(state)
    if feedback:
        parts.append("PREVIOUS ATTEMPT REJECTED - the framework checked the final code and the chosen "
                     "strategy was not in it. Feedback:\n" + feedback)
    diag = _error_profile(best.get("model_metrics") or {})
    if diag:
        parts.append(diag)
    sonda = state.get("portfolio_summary")
    if sonda:
        parts.append(sonda)
    fr = (state.get("feature_relations") or {}).get("linear_signal") or {}
    if fr.get("nonlinear_gain") is not None:
        parts.append(f"Measured non-linearity gain on this dataset: {fr['nonlinear_gain']:+.4f} "
                     f"(linear {fr['linear']:.4f} vs flexible {fr['nonlinear']:.4f}).")
    parts.append(f"You have at most {MAX_TOOL_CALLS} tool calls. Begin with read_code.")
    return "\n\n".join(parts)


def tool_code_generator_node(state: MLState) -> MLState:
    start = time.time()
    iteration = state.get("iteration_count", 0)
    best = state.get("current_best_solution") or {}

    # kod roboczy: najlepszy dotad, a w iteracji 0 - najprostszy z sondy
    working = best.get("generated_code") or _baseline_code(state)
    work_state = dict(state)
    work_state["working_code"] = working
    work_state["commit_requested"] = False
    work_state["edit_history"] = []
    work_state["last_quick_eval"] = None
    work_state["quick_snapshots"] = []

    print(f"=== GENERATOR Z NARZEDZIAMI (iteracja {iteration}, {describe('code_generator_agent')}) ===")
    # migawka stanu poczatkowego: przyjety kod nigdy nie bedzie gorszy (w quick_eval) od startowego
    print("    [framework] quick_eval stanu poczatkowego -> " + quick_eval(work_state)[:90].replace("\n", " "))
    log_dir = get_solutions_dir(state)  # katalog zbioru, obok metrics_iteration_*.json
    temperature, seed = generation_params(state)
    llm = get_llm("code_generator_agent", temperature=temperature, seed=seed)
    text, log = run_with_tools(llm, _prompt(state, working), TOOLS,
                               work_state, agent="code_generator", max_calls=MAX_TOOL_CALLS,
                               system=SYSTEM, log_dir=log_dir)

    final_code = work_state["working_code"]
    edits = work_state.get("edit_history") or []
    # Wybor koncowy po migawkach quick_eval. Przy wymuszonym kontrakcie argmax liczy sie
    # tylko po migawkach SPELNIAJACYCH kontrakt - inaczej framework sam lamie kontrakt
    # (zmierzone: akcja 'ensemble', zespoly gorsze w quick_eval, auto-revert przywrocil kod
    # bez zespolu i wymusil powtorke - dwa razy z rzedu, 2x20 wywolan za nic).
    snapshots = work_state.get("quick_snapshots") or []
    focus = state.get("change_focus")
    if state.get("enforce_contract") and focus and snapshots:
        compliant = [sn for sn in snapshots if check_contract(focus, working, sn["code"], strict=True)[0]]
        if compliant:
            best_ok = max(compliant, key=lambda sn: sn["score"])
            if not check_contract(focus, working, final_code, strict=True)[0]:
                print(f"=== GENERATOR: kod koncowy nie spelnia kontraktu '{focus}'; biore najlepsza "
                      f"migawke, ktora go spelnia ({best_ok['score']:.4f}) ===")
                final_code = best_ok["code"]
            snapshots = compliant
    if not work_state.get("commit_requested") and snapshots:
        best_snap = max(snapshots, key=lambda sn: sn["score"])
        if best_snap["code"] != final_code:
            print(f"=== GENERATOR: przywracam kod z najlepszego quick_eval ({best_snap['score']:.4f}), "
                  f"ostatni stan roboczy nie byl najlepszy ===")
            final_code = best_snap["code"]
    s = log.summary()
    tk = s["tokens"]
    print(f"=== GENERATOR: {len(edits)} edycji, {s['calls']} wywolan narzedzi, "
          f"wynik uzyty w decyzji: {s['result_referenced']}/{s['calls']}, "
          f"commit={'tak' if work_state.get('commit_requested') else 'nie (przyjmuje kod roboczy)'}, "
          f"tokeny in={tk['input']} out={tk['output']} cache={tk['cache_read']} ({tk['llm_calls']} wywolan LLM) ===")

    config = {
        "generated_code": final_code,
        "pipeline_code": extract_section(final_code, "ALGORITHM_SELECTION") or "",
        "model_code": extract_section(final_code, "HYPERPARAMETERS") or "",
    }
    note = work_state.get("commit_note") or (text[:200] if text else "")
    message = create_code_generation_message(config, f"[tools] {note}")
    ret = create_code_generation_return_state(state, message, None, time.time() - start)
    ret["tool_usage_summary"] = {**s, "edits": len(edits), "iteration": iteration}
    ret["total_tokens"] = state.get("total_tokens", 0) + tk["input"] + tk["output"]
    return ret
