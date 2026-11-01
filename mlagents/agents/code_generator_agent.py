import time

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from mlagents.llm import generation_params, get_llm

from mlagents.agent_utils.code_generator_utils import (
    create_no_change_focus_generator_prompt,
    create_decision_rule_prompt,
    create_ensemble_prompt,
    create_code_generation_message,
    create_code_generation_return_state,
    extract_section,
    replace_section,
    create_feature_engineering_update_prompt,
    create_optuna_optimization_prompt,
    create_algorithm_selection_prompt,
    create_duplicate_warning,
    create_start_from_probe_note,
    create_tried_on_leader_note,
    create_tuning_prompt,
    data_context_for_prompt,
    leader_id,
)
from mlagents.state import MLState
from mlagents.utils.extract_json import extract_json_from_output
from mlagents.utils.extract_text import extract_algorithm_from_code


def run_history_for_prompt(state) -> str:
    """Lista pipeline'ów już zbudowanych w tym przebiegu — do KAŻDEGO promptu.

    Pomiar na 270 iteracjach: 51% z nich odtwarzało konfigurację użytą wcześniej,
    czyli połowa budżetu szła na powtórki. Generator nie miał skąd wiedzieć,
    co już było, bo dowiadywał się o tym dopiero z komunikatu o duplikacie.
    """
    # Ranking sondy portfelowej jest podawany ZAWSZE, takze w iteracji 0 —
    # to jedyny moment, w ktorym LLM widzi zmierzone punkty przed pierwsza proba.
    sonda = state.get("portfolio_summary") or ""
    if state.get("executor_fixes"):
        sonda += _tried_on_leader(state)

    widziane = state.get("seen_code_hashes") or []
    if not widziane:
        return sonda
    # Dziennik prob z WYNIKAMI. Sama lista zbudowanych pipeline'ow mowi, czego nie
    # powtarzac, ale nie pozwala wyciagnac wniosku - do tego potrzebne sa liczby.
    dziennik = [w for w in (state.get("trial_log") or []) if w.get("accuracy") is not None]
    if dziennik:
        return sonda + _raport_prob(dziennik, state)

    pozycje = []
    for i, odcisk in enumerate(widziane[-8:], 1):
        czytelne = []
        for czesc in odcisk.split("|"):
            nazwa, _, wart = czesc.partition(":")
            if wart and nazwa != "hp":
                czytelne.append(f"{nazwa}={wart}")
        pozycje.append(f"  {i}. " + (", ".join(czytelne) or "(pusta konfiguracja)"))
    tekst = (sonda + "\nPIPELINE'Y JUŻ ZBUDOWANE W TYM PRZEBIEGU — nie powtarzaj żadnego:\n"
             + "\n".join(pozycje)
             + "\nKażda nowa próba MUSI różnić się od powyższych co najmniej jednym elementem.\n")

    # Zmiany, które nie ruszyły wyniku ani o bit — najczęściej dwa skalery w jednym
    # pipelinie, gdzie drugi kasuje pierwszy. Bez tej informacji LLM powtarza je.
    puste = state.get("no_op_notes") or []
    if puste:
        tekst += ("\nZMIANY, KTÓRE NIE ZMIENIŁY WYNIKU ANI O BIT — nie powtarzaj ich:\n"
                  + "\n".join(f"  - {n}" for n in puste[-4:])
                  + "\nUwaga: skaler afiniczny (MinMax, Robust, MaxAbs) umieszczony PRZED "
                    "StandardScaler w tym samym pipelinie nie ma żadnego wpływu — "
                    "standaryzacja kasuje jego działanie. Stosuj DOKŁADNIE JEDEN etap "
                    "skalowania.\n")
    return tekst

def _tried_on_leader(state) -> str:
    """Wczesniejsze proby zamowionej akcji wobec obecnego lidera (poprawki executor_fixes)."""
    akcja = state.get("change_focus")
    lider = leader_id(state.get("current_best_solution"))
    if not akcja or not lider:
        return ""
    proby = [dict(w, readable=_czytelny(w.get("fingerprint")))
             for w in (state.get("trial_log") or [])
             if w.get("strategy") == akcja and w.get("leader") == lider]
    return create_tried_on_leader_note(akcja, proby)


def _czytelny(odcisk: str) -> str:
    """Odcisk konfiguracji -> zwiezly opis dla czlowieka i modelu."""
    czesci = []
    for czesc in (odcisk or "").split("|"):
        nazwa, _, wart = czesc.partition(":")
        if wart and nazwa != "hp":
            czesci.append(wart)
    return " + ".join(czesci) or "(pusta konfiguracja)"


def _raport_prob(dziennik: list, state) -> str:
    """Proby posortowane od najlepszej, plus diagnostyka najlepszego modelu.

    Trzy informacje, ktorych prompt dotad nie zawieral, a ktore system liczyl i wyrzucal:
    wynik przy kazdej konfiguracji, recall per klasa najlepszego modelu oraz rozrzut
    miedzy foldami. Bez pierwszej z historii nie da sie wnioskowac; bez drugiej przy
    dziesieciu klasach "0,72" nie niesie wskazowki; bez trzeciej poprawa o 0,003 wyglada
    jak sukces, choc mie\u015bci sie w szumie.
    """
    posort = sorted(dziennik, key=lambda w: -(w.get("accuracy") or 0))
    linie = ["", "PROBY W TYM PRZEBIEGU (posortowane od najlepszej):"]
    for w in posort[:10]:
        std = f"   rozrzut foldow {w['fold_std']:.3f}" if w.get("fold_std") else ""
        linie.append(f"  {w['accuracy']:.4f}  {_czytelny(w.get('fingerprint'))}{std}")

    odrzucone = [w for w in (state.get("trial_log") or []) if w.get("status") == "rejected"]
    for w in odrzucone[-3:]:
        linie.append(f"  ----    {_czytelny(w.get('fingerprint'))}   odrzucone: {w.get('reason', '')}")

    naj = posort[0]
    pc = naj.get("per_class") or {}
    if pc.get("recall"):
        rec = sorted(pc["recall"].items(), key=lambda kv: kv[1])
        sup = pc.get("support", {})
        linie += ["", "NAJLEPSZY MODEL - GDZIE SIE MYLI:"]
        for k, v in rec[:3]:
            linie.append(f"  klasa {k}: recall {v:.2f} ({sup.get(k, '?')} przykladow)")
        if len(rec) > 3:
            linie.append(f"  najlepsza klasa {rec[-1][0]}: recall {rec[-1][1]:.2f}")
    for a, b, n in (naj.get("confusions") or [])[:3]:
        linie.append(f"  mylone: {a} -> {b} ({n}x)")

    if naj.get("fold_std"):
        linie += ["", f"Rozrzut foldow najlepszego modelu: {naj['fold_std']:.3f}. "
                      f"Poprawa mniejsza niz tyle miesci sie w szumie."]
    linie.append("")
    return "\n".join(linie)


def _extend_algorithm_selection(code: str, new_code: str) -> str:
    """Dopisuje nowy kod do ALGORITHM_SELECTION lidera zamiast go zastepowac.

    Zespol i regula decyzyjna owijaja ISTNIEJACY pipeline, a jego importy (imputer, skaler,
    poprzedni klasyfikator) czesto siedza wlasnie w tej sekcji. Zastapienie jej gubilo je:
    w badaniu Haiku 5 odrzuconych iteracji z 'undefined name SVC / VotingClassifier'.
    Powtorzony import jest nieszkodliwy.
    """
    old = extract_section(code, "ALGORITHM_SELECTION")
    if not new_code:
        return code
    if old is None:
        return replace_section(code, "ALGORITHM_SELECTION", new_code)
    return replace_section(code, "ALGORITHM_SELECTION", old.rstrip() + "\n" + new_code)


load_dotenv()


def code_generator_agent_node(state: MLState) -> MLState:
    print(state.get('execution_time'))
    print(state.get('total_tokens'))
    start = time.time()
    temperature, seed = generation_params(state)
    llm = get_llm("code_generator_agent", temperature=temperature, seed=seed)

    data_analysis = state.get("data_analysis", {})
    target_analysis = state.get("target_analysis", {})
    feature_engineering = state.get("feature_engineering", {})

    change_focus = state.get("change_focus", None)
    best_solution = state.get("current_best_solution", None)

    duplicate_warning = ""
    messages = state.get("messages", [])
    for msg in reversed(messages):
        msg_data = msg.additional_kwargs if hasattr(msg, "additional_kwargs") else (msg if isinstance(msg, dict) else {})
        if msg_data.get("type") == "code_execution" and msg_data.get("execution_status") == "duplicate":
            for msg2 in reversed(messages):
                msg2_data = msg2.additional_kwargs if hasattr(msg2, "additional_kwargs") else (msg2 if isinstance(msg2, dict) else {})
                if msg2_data.get("type") == "code_generation":
                    duplicate_warning = create_duplicate_warning(change_focus, msg2_data.get("generated_code", ""))
                    break
            break

    # Informacja zwrotna z niezrealizowanego kontraktu ma pierwszeństwo przed
    # ostrzeżeniem o duplikacie — jest konkretniejsza (mówi CO nie zostało zrobione).
    for msg in reversed(messages):
        md = msg.additional_kwargs if hasattr(msg, "additional_kwargs") else (msg if isinstance(msg, dict) else {})
        if md.get("type") == "code_execution":
            if md.get("execution_status") in ("contract_failed", "duplicate_retry"):
                duplicate_warning = md.get("error_details", "") or duplicate_warning
            break

    data_focus_areas = ['encoding_method', 'scaling_method', 'feature_selection', 'class_balancing',
                        'derived_features']

    if change_focus is None:
        prompt = create_no_change_focus_generator_prompt(
            state.get("user_objective", ""),
            data_analysis,
            target_analysis,
            feature_engineering
        )
        if state.get("executor_fixes"):
            prompt = create_start_from_probe_note(state.get("portfolio_results")) + prompt
        if duplicate_warning:
            prompt = duplicate_warning + "\n\n" + prompt
        prompt = run_history_for_prompt(state) + prompt
        response = llm.invoke([HumanMessage(content=prompt)])
        result = response.content
        config = extract_json_from_output(result)
        message = create_code_generation_message(config, "Initial generated code for ML pipeline")
        end = time.time()
        return create_code_generation_return_state(state, message, response, (end - start))

    elif change_focus == "HYPERPARAMETERS":
        if best_solution and 'generated_code' in best_solution:
            base_code = best_solution.get("generated_code", "")
            model_line = extract_section(base_code, "HYPERPARAMETERS")
            model_type = extract_algorithm_from_code(model_line)
            fixes = bool(state.get("executor_fixes"))
            prompt = (create_tuning_prompt(base_code, model_type) if fixes
                      else create_optuna_optimization_prompt(base_code, model_type))
            if duplicate_warning:
                prompt = duplicate_warning + "\n\n" + prompt
            prompt = run_history_for_prompt(state) + prompt
            response = llm.invoke([HumanMessage(content=prompt)])
            updates = extract_json_from_output(response.content)
            new_imports = updates.get("new_imports", "")
            optuna_code = updates.get("new_hyperparameters_code" if fixes else "optuna_implementation", "")
            generated_code = base_code
            if new_imports:
                old_imports = extract_section(generated_code, "IMPORTS")
                if old_imports is None:
                    # Lider bez sekcji IMPORTS (zdarza sie po przepisaniu przez debugger):
                    # wczesniej None + str przerywalo caly przebieg (vehicle, 31.10.2026).
                    generated_code = new_imports + "\n" + generated_code
                else:
                    generated_code = replace_section(generated_code, "IMPORTS",
                                                     old_imports + "\n" + new_imports)
            generated_code = replace_section(generated_code, "HYPERPARAMETERS", optuna_code)
            if not fixes:
                generated_code = replace_section(generated_code, "MODEL_TRAINING",
                    "# model and clf already defined and fitted in HYPERPARAMETERS (Optuna)")
            config = {
                "generated_code": generated_code,
                "pipeline_code": extract_section(generated_code, "FEATURE_ENGINEERING"),
                "model_code": ("Tuned (nested CV) " if fixes else "Optuna Optimized ") + model_type
            }
            message = create_code_generation_message(config, f"Optuna optimization for {model_type}")
        else:
            prompt = create_no_change_focus_generator_prompt(
                state.get("user_objective", ""),
                data_analysis,
                target_analysis,
                feature_engineering
            )
            prompt = run_history_for_prompt(state) + prompt
            response = llm.invoke([HumanMessage(content=prompt)])
            config = extract_json_from_output(response.content)
            message = create_code_generation_message(config, "Generated code (Fallback)")
        end = time.time()
        return create_code_generation_return_state(state, message, response, (end - start))

    elif change_focus == "ALGORITHM_SELECTION":
        if not best_solution or 'generated_code' not in best_solution:
            prompt = create_no_change_focus_generator_prompt(
                state.get("user_objective", ""),
                data_analysis,
                target_analysis,
                feature_engineering
            )
            prompt = run_history_for_prompt(state) + prompt
            response = llm.invoke([HumanMessage(content=prompt)])
            config = extract_json_from_output(response.content)
            message = create_code_generation_message(config, "Generated code (Fallback)")
        else:
            original_code = best_solution.get("generated_code", "")

            performance_history = []
            for sol in state.get("solution_history", []):
                algo = extract_algorithm_from_code(sol.get("generated_code", ""))
                performance_history.append({
                    "algorithm": algo,
                    "metrics": sol.get("model_metrics", {})
                })

            data_characteristics = {
                "problem_type": target_analysis.get("problem_type", "classification"),
                "n_samples": data_analysis.get("data_length", "unknown"),
                "n_features": len(data_analysis.get("columns", [])),
                "class_balance": data_analysis.get("class_balance", "unknown")
            }

            prompt = create_algorithm_selection_prompt(
                original_code,
                performance_history,
                data_characteristics,
                target_analysis,
                portfolio_results=state.get("portfolio_results"),
            )
            if duplicate_warning:
                prompt = duplicate_warning + "\n\n" + prompt
            prompt = run_history_for_prompt(state) + prompt
            response = llm.invoke([HumanMessage(content=prompt)])
            algorithm_choice = extract_json_from_output(response.content)

            new_model_code = algorithm_choice.get("model_code", "")
            new_import = algorithm_choice.get("import_statement", "")
            reasoning = algorithm_choice.get("reasoning", "")

            print(f"Algorithm selected: {algorithm_choice.get('algorithm', 'unknown')}")
            print(f"Reasoning: {reasoning}")

            modified_code = replace_section(original_code, "HYPERPARAMETERS", new_model_code)
            modified_code = replace_section(modified_code, "ALGORITHM_SELECTION", new_import)

            config = {
                "generated_code": modified_code,
                "pipeline_code": extract_section(modified_code, "FEATURE_ENGINEERING") or "",
                "model_code": extract_section(modified_code, "HYPERPARAMETERS") or ""
            }
            message = create_code_generation_message(config, f"Modified algorithm: {reasoning}")
        end = time.time()
        return create_code_generation_return_state(state, message, None, (end - start))

    elif change_focus == "ensemble" and best_solution and 'generated_code' in best_solution:
        original_code = best_solution.get("generated_code", "")
        performance_history = [{"algorithm": extract_algorithm_from_code(sol.get("generated_code", "")),
                                "metrics": sol.get("model_metrics", {})}
                               for sol in state.get("solution_history", [])]
        prompt = (run_history_for_prompt(state) + (duplicate_warning + "\n\n" if duplicate_warning else "")
                  + create_ensemble_prompt(original_code, performance_history))
        response = llm.invoke([HumanMessage(content=prompt)])
        out = extract_json_from_output(response.content)
        modified_code = _extend_algorithm_selection(original_code, out.get("new_algorithm_selection_code", ""))
        modified_code = replace_section(modified_code, "HYPERPARAMETERS", out.get("new_hyperparameters_code", ""))
        config = {
            "generated_code": modified_code,
            "pipeline_code": extract_section(modified_code, "ALGORITHM_SELECTION") or "",
            "model_code": extract_section(modified_code, "HYPERPARAMETERS") or "",
        }
        message = create_code_generation_message(config, "Replaced the classifier with an ensemble")
        end = time.time()
        return create_code_generation_return_state(state, message, response, (end - start))

    elif change_focus == "decision_rule" and best_solution and 'generated_code' in best_solution:
        original_code = best_solution.get("generated_code", "")
        prompt = (run_history_for_prompt(state) + (duplicate_warning + "\n\n" if duplicate_warning else "")
                  + create_decision_rule_prompt(original_code, best_solution.get("model_metrics") or {}))
        response = llm.invoke([HumanMessage(content=prompt)])
        out = extract_json_from_output(response.content)
        modified_code = _extend_algorithm_selection(original_code, out.get("new_algorithm_selection_code", ""))
        modified_code = replace_section(modified_code, "HYPERPARAMETERS", out.get("new_hyperparameters_code", ""))
        config = {
            "generated_code": modified_code,
            "pipeline_code": extract_section(modified_code, "ALGORITHM_SELECTION") or "",
            "model_code": extract_section(modified_code, "HYPERPARAMETERS") or "",
        }
        message = create_code_generation_message(config, "Added decision rule around the pipeline")
        end = time.time()
        return create_code_generation_return_state(state, message, response, (end - start))

    elif change_focus in data_focus_areas:
        if best_solution and 'generated_code' in best_solution:
            base_code = best_solution.get("generated_code", "")
            prompt = create_feature_engineering_update_prompt(
                current_code=base_code,
                change_focus=change_focus,
                feature_engineering=feature_engineering,
                data_context=data_context_for_prompt(
                    state.get("data_file_path"), target_analysis.get("target_variable"),
                    state.get("dataset_description", ""))
            )
            if duplicate_warning:
                prompt = duplicate_warning + "\n\n" + prompt
            prompt = run_history_for_prompt(state) + prompt
            response = llm.invoke([HumanMessage(content=prompt)])
            result = response.content
            updates = extract_json_from_output(result)
            new_imports = updates.get("new_imports_code", "")
            new_fe = updates.get("new_feature_engineering_code", "")
            new_hp = updates.get("new_hyperparameters_code", "")

            generated_code = base_code
            if new_imports:
                generated_code = replace_section(generated_code, "IMPORTS", new_imports)
            if new_fe:
                generated_code = replace_section(generated_code, "FEATURE_ENGINEERING", new_fe)
            if new_hp:
                # krok uczony z danych idzie do Pipeline'u (PIPELINE_STEP_FOCUS)
                generated_code = replace_section(generated_code, "HYPERPARAMETERS", new_hp)

            config = {
                "generated_code": generated_code,
                "pipeline_code": new_fe or new_hp,
                "model_code": extract_section(generated_code, "HYPERPARAMETERS")
            }
            message = create_code_generation_message(config, f"Updated feature engineering for {change_focus}")
        else:
            prompt = create_no_change_focus_generator_prompt(
                state.get("user_objective", ""),
                data_analysis,
                target_analysis,
                feature_engineering
            )
            prompt = run_history_for_prompt(state) + prompt
            response = llm.invoke([HumanMessage(content=prompt)])
            config = extract_json_from_output(response.content)
            message = create_code_generation_message(config, f"Initial code for {change_focus}")
        end = time.time()
        return create_code_generation_return_state(state, message, response, (end - start))

    else:
        prompt = create_no_change_focus_generator_prompt(
            state.get("user_objective", ""),
            data_analysis,
            target_analysis,
            feature_engineering
        )
        prompt = run_history_for_prompt(state) + prompt
        response = llm.invoke([HumanMessage(content=prompt)])
        config = extract_json_from_output(response.content)
        message = create_code_generation_message(config, "Generated code (Generic Fallback)")
        end = time.time()
        return create_code_generation_return_state(state, message, response, (end - start))


def get_improvement_context(state: MLState) -> str:
    messages = state.get("messages", [])
    current_iteration = state.get("iteration_count", 0)

    if current_iteration == 0:
        return ""

    context_parts = []

    validation_messages = []
    improvement_messages = []
    execution_messages = []

    for message in reversed(messages):
        msg_data = None

        if hasattr(message, 'additional_kwargs'):
            msg_data = message.additional_kwargs
        elif isinstance(message, dict):
            msg_data = message

        if not msg_data:
            continue

        msg_type = msg_data.get("type")

        if msg_type == "validation":
            validation_messages.append(msg_data)
        elif msg_type == "improvement":
            improvement_messages.append(msg_data)
        elif msg_type == "code_execution":
            execution_messages.append(msg_data)

    if validation_messages:
        assessment = validation_messages[0].get("model_assessment", "")
        if assessment:
            context_parts.append(f"ANALYSIS OF PREVIOUS FAILURE CAUSE:\n{assessment}\n")

    if improvement_messages:
        actions = improvement_messages[0].get("recommended_actions", [])
        root_cause = improvement_messages[0].get("root_cause_analysis", "")

        if root_cause:
            context_parts.append(f"ROOT CAUSE ANALYSIS:\n{root_cause}\n")

        if actions:
            context_parts.append("RECOMMENDATIONS FROM THE IMPROVEMENT AGENT:")
            for i, action in enumerate(actions, 1):
                context_parts.append(f"{i}. {action}")
            context_parts.append("")

    if execution_messages:
        error_details = execution_messages[0].get("error_details", "")
        execution_logs = execution_messages[0].get("execution_logs", "")

        if error_details:
            context_parts.append(f"DETAILED ERROR LOG FROM PREVIOUS ITERATION:\n{error_details}\n")
        elif execution_logs:
            context_parts.append(f"EXECUTION LOGS FROM PREVIOUS ITERATION:\n{execution_logs}\n")

    if not context_parts:
        return ""

    context_parts.append(
        "CRITICAL: The new feature engineering plan was formulated based on the ABOVE analysis. Implement it to fix the identified issues.")

    return "\n".join(context_parts)