from datetime import timedelta

from langgraph.constants import END
from langgraph.graph import StateGraph

from mlagents.probe.node import portfolio_probe_node
from mlagents.surrogate.node import surrogate_node
from mlagents.agents.tool_code_generator import tool_code_generator_node
from mlagents.surrogate.expand import expand_space_node
from mlagents.surrogate.record_node import record_result_node
from mlagents.surrogate.renderer_node import spec_renderer_node
from mlagents.agents.code_execution_agent import code_executor_agent_node, get_solutions_dir
from mlagents.control.state_snapshot import maybe_snapshot
from mlagents.agents.explanation_agent import explanation_agent_node
from mlagents.agents.improvement_agent import improvement_agent_node
from mlagents.agents.question_generation_agent import question_generator_agent_node
from mlagents.agents.search_agent import research_executor_agent_node
from mlagents.agents.search_validator_agent import search_validator_agent_node
from mlagents.agents.validation_agent import validation_agent_node
from mlagents.agents.debugger_agent import debugger_agent_node
from mlagents.state import MLState
from mlagents.agents.data_agent import data_agent_node
from mlagents.agents.target_agent import target_agent_node
from mlagents.agents.feature_agent import feature_agent_node
from mlagents.agents.code_generator_agent import code_generator_agent_node


def route_after_debug(state: MLState) -> str:
    messages = state.get("messages", [])
    max_debug = state.get("max_debug_attempts", 3)
    current_iteration = state.get("iteration_count", 0)

    retry_count = 0
    for msg in reversed(messages):
        if hasattr(msg, 'additional_kwargs'):
            msg_data = msg.additional_kwargs
        elif isinstance(msg, dict):
            msg_data = msg
        else:
            continue

        if msg_data.get("type") == "code_execution":
            msg_iter = msg_data.get("iteration", current_iteration)
            if msg_iter == current_iteration and msg_data.get("execution_status") == "error":
                retry_count += 1
            elif msg_iter != current_iteration:
                break

    print(f"=== DEBUG ROUTING: retry {retry_count}/{max_debug} ===")

    if retry_count >= max_debug:
        print(f"-> Debug cap reached ({retry_count}/{max_debug}). Routing to improvement_agent.")
        return "improvement_agent"

    print(f"-> Retry {retry_count}/{max_debug}. Routing back to code_executor_agent.")
    return "code_executor_agent"


def route_after_execution(state: MLState) -> str:
    messages = state.get("messages", [])

    print("=== DEBUG: EXECUTION ROUTING ===")

    for message in reversed(messages):
        if hasattr(message, 'additional_kwargs') and message.additional_kwargs.get("type") == "code_execution":
            status = message.additional_kwargs.get("execution_status", "")
            if status == "error":
                print("-> Execution FAILED. Routing to debugger_agent")
                return "debugger_agent"
            if status in ("contract_failed", "duplicate_retry"):
                print(f"-> {status}: wracam do code_generator_agent")
                return "code_generator_agent"
            print("-> Execution PASSED. Routing to validation_agent")
            return "validation_agent"

        elif isinstance(message, dict) and message.get("type") == "code_execution":
            status = message.get("execution_status", "")
            if status == "error":
                print("-> Execution FAILED. Routing to debugger_agent")
                return "debugger_agent"
            if status in ("contract_failed", "duplicate_retry"):
                print(f"-> {status}: wracam do code_generator_agent")
                return "code_generator_agent"
            print("-> Execution PASSED. Routing to validation_agent")
            return "validation_agent"

    print("-> No execution status found. Defaulting to validation_agent")
    return "validation_agent"


def route_after_surrogate(state: MLState) -> str:
    """Surogat kręci pętlą aż do wyczerpania budżetu. Bez rozgałęzień na strategie —
    kolejna specyfikacja jest zawsze renderowana, nigdy negocjowana z LLM-em."""
    iteration = state.get("iteration_count", 0)
    print(f"=== SUROGAT ROUTING: iteracja {iteration}/{state.get('max_iterations', 30)} ===")
    if iteration >= state.get("max_iterations", 30):
        print("Budżet wyczerpany, koniec")
        return END
    return "spec_renderer"


def create_surrogate_workflow():
    """Ramię surogatowe: sonda -> las -> renderer -> wykonanie -> las -> ...

    Bez `code_generator_agent`, bez `improvement_agent`, bez funkcji nagrody.
    LLM uczestniczy tylko w analizie danych i celu (data_agent, target_agent).
    """
    workflow = StateGraph(MLState)
    workflow.add_node('data_agent', data_agent_node)
    workflow.add_node('target_agent', target_agent_node)
    workflow.add_node('portfolio_probe', portfolio_probe_node)
    # Rozszerzenie przestrzeni PO sondzie, bo propozycje maja sie opierac
    # na zmierzonych wynikach, nie na priorze.
    workflow.add_node('expand_space', expand_space_node)
    workflow.add_node('surrogate', surrogate_node)
    workflow.add_node('spec_renderer', spec_renderer_node)
    workflow.add_node('code_executor_agent', code_executor_agent_node)
    # Zapis wyniku bez LLM. `validation_agent` wywoluje gpt-4o po zdanie oceniajace,
    # a surogat czyta stamtad wylacznie liczbe. Przy budzecie 30 to 30 wywolan na
    # przebieg za tekst, ktorego nic nie uzywa. Ksiegowanie zostaje w calosci.
    workflow.add_node('record_result', record_result_node)

    workflow.set_entry_point('data_agent')
    workflow.add_edge('data_agent', 'target_agent')
    workflow.add_edge('target_agent', 'portfolio_probe')
    workflow.add_edge('portfolio_probe', 'expand_space')
    workflow.add_edge('expand_space', 'surrogate')
    workflow.add_edge('spec_renderer', 'code_executor_agent')
    # blad wykonania nie uruchamia debuggera: kod pochodzi z szablonu, wiec blad
    # oznacza niewykonalna specyfikacje - wracamy do lasu po nastepna
    workflow.add_edge('code_executor_agent', 'record_result')
    workflow.add_edge('record_result', 'surrogate')
    workflow.add_conditional_edges('surrogate', route_after_surrogate,
                                   {'spec_renderer': 'spec_renderer', END: END})
    return workflow.compile()


def with_snapshot(node):
    """Generator, ktory przed praca zapisuje zamrozony stan (--snapshot-states, zadanie 0.5)."""
    def wrapped(state: MLState) -> MLState:
        if state.get("snapshot_states"):
            maybe_snapshot(state, get_solutions_dir(state))
        return node(state)
    return wrapped


def create_replay_workflow(generator: str = "prompt"):
    """Jedno zamowienie z zamrozonego stanu: generator -> wykonawca, z tymi samymi petlami
    co w przebiegu (kontrakt, ponowna proba po duplikacie, debugger). Konczy sie tam, gdzie
    przebieg poszedlby do walidacji albo - po wyczerpaniu debuggera - do sterownika."""
    workflow = StateGraph(MLState)
    generator_node = tool_code_generator_node if generator == "tools" else code_generator_agent_node
    workflow.add_node('code_generator_agent', generator_node)
    workflow.add_node('code_executor_agent', code_executor_agent_node)
    workflow.add_node('debugger_agent', debugger_agent_node)
    workflow.set_entry_point('code_generator_agent')
    workflow.add_edge('code_generator_agent', 'code_executor_agent')
    workflow.add_conditional_edges('code_executor_agent', route_after_execution, {
        'debugger_agent': 'debugger_agent', 'validation_agent': END,
        'code_generator_agent': 'code_generator_agent'})
    workflow.add_conditional_edges('debugger_agent', route_after_debug, {
        'code_executor_agent': 'code_executor_agent', 'improvement_agent': END})
    return workflow.compile()


def create_ml_workflow(with_explanation: bool = False, generator: str = "prompt", entry: str = "data_agent"):
    """entry: wezel startowy; `code_generator_agent` uruchamia caly graf od zapisanego planu (WorldCIST).

    generator: 'prompt' (dzisiejszy, oddaje caly skrypt) albo 'tools' (przyrostowy,
    z narzedziami). Nazwa wezla w grafie jest ta sama, wiec routing nie wymaga zmian."""
    workflow = StateGraph(MLState)
    generator_node = with_snapshot(
        tool_code_generator_node if generator == "tools" else code_generator_agent_node)

    workflow.add_node('data_agent', data_agent_node)
    workflow.add_node('target_agent', target_agent_node)
    workflow.add_node('portfolio_probe', portfolio_probe_node)
    workflow.add_node('feature_agent', feature_agent_node)
    workflow.add_node('code_generator_agent', generator_node)
    workflow.add_node('code_executor_agent', code_executor_agent_node)
    workflow.add_node('debugger_agent', debugger_agent_node)
    workflow.add_node('validation_agent', validation_agent_node)
    workflow.add_node('improvement_agent', improvement_agent_node)

    workflow.set_entry_point(entry)
    workflow.add_edge('data_agent', 'target_agent')
    workflow.add_edge('target_agent', 'portfolio_probe')
    workflow.add_edge('portfolio_probe', 'feature_agent')
    workflow.add_edge('feature_agent', 'code_generator_agent')
    workflow.add_edge('code_generator_agent', 'code_executor_agent')

    workflow.add_conditional_edges(
        'code_executor_agent',
        route_after_execution,
        {
            'debugger_agent': 'debugger_agent',
            'validation_agent': 'validation_agent',
            'code_generator_agent': 'code_generator_agent'
        }
    )

    workflow.add_conditional_edges(
        'debugger_agent',
        route_after_debug,
        {
            'code_executor_agent': 'code_executor_agent',
            'improvement_agent': 'improvement_agent'
        }
    )

    workflow.add_conditional_edges(
        'improvement_agent',
        route_after_improvement,
        {
            'data_agent': 'data_agent',
            'target_agent': 'target_agent',
            'feature_agent': 'feature_agent',
            'code_generator_agent': 'code_generator_agent',
            END: END
        }
    )

    if with_explanation:
        workflow.add_node('question_generator_agent', question_generator_agent_node)
        workflow.add_node('research_executor_agent', research_executor_agent_node)
        workflow.add_node('search_validator_agent', search_validator_agent_node)
        workflow.add_node('explanation_agent', explanation_agent_node)

        workflow.add_conditional_edges('validation_agent', route_after_validation, {
            'question_generator_agent': 'question_generator_agent',
            'improvement_agent': 'improvement_agent',
            END: END
        })

        workflow.add_edge('question_generator_agent', 'research_executor_agent')
        workflow.add_edge('research_executor_agent', 'search_validator_agent')
        workflow.add_edge('search_validator_agent', 'explanation_agent')
        workflow.add_edge('explanation_agent', END)

    else:
        workflow.add_conditional_edges('validation_agent', route_after_validation, {
            'question_generator_agent': END,
            'improvement_agent': 'improvement_agent',
            END: END
        })

    return workflow.compile()


def route_after_validation(state: MLState) -> str:
    messages = state.get("messages", [])

    print("=== DEBUG: VALIDATION ROUTING ===")
    print(f"Total messages: {len(messages)}")

    for message in reversed(messages):
        if hasattr(message, 'additional_kwargs') and message.additional_kwargs.get("type") == "validation":
            status = message.additional_kwargs.get("validation_status", "")
            print(f"Found validation status (additional_kwargs): {status}")
            if status == "passed" and state.get("ignore_stop_target"):
                print("→ Cel osiagniety, ale --no-stop: dalej do limitu iteracji")
                return "improvement_agent"
            if status == "passed":
                print("→ Routing to question_generator_agent")
                return "question_generator_agent"
            elif status in ["failed", "needs_improvement"]:
                print("→ Routing to improvement_agent")
                return "improvement_agent"
            else:
                print(f"→ Unknown status '{status}', ending")
                return END

        elif isinstance(message, dict) and message.get("type") == "validation":
            status = message.get("validation_status", "")
            print(f"Found validation status (dict): {status}")
            if status == "passed" and state.get("ignore_stop_target"):
                print("→ Cel osiagniety, ale --no-stop: dalej do limitu iteracji")
                return "improvement_agent"
            if status == "passed":
                print("→ Routing to question_generator_agent")
                return "question_generator_agent"
            elif status in ["failed", "needs_improvement"]:
                print("→ Routing to improvement_agent")
                return "improvement_agent"
            else:
                print(f"→ Unknown status '{status}', ending")
                return END

    print("→ No validation message found, ending")
    print("=== END DEBUG ===")
    return END


def route_after_improvement(state: MLState) -> str:
    messages = state.get("messages", [])
    current_iteration = state.get("iteration_count", 0)

    print("=== DEBUG: IMPROVEMENT ROUTING ===")
    print(f"Current iteration: {current_iteration}")

    if current_iteration >= state.get("max_iterations", 3):
        print("Maximum iterations reached, ending")
        return END

    for message in reversed(messages):
        if hasattr(message, 'additional_kwargs') and message.additional_kwargs.get("type") == "improvement":
            restart_point = message.additional_kwargs.get("restart_point", "END")
            print(f"Found restart point (additional_kwargs): {restart_point}")
            return restart_point
        elif isinstance(message, dict) and message.get("type") == "improvement":
            restart_point = message.get("restart_point", "END")
            print(f"Found restart point (dict): {restart_point}")
            return restart_point

    print("No improvement message found, ending")
    print("=== END DEBUG ===")
    return END


def get_analysis_results(final_state: MLState) -> dict:
    return {
        "data_analysis": final_state.get("data_analysis", {}),
        "target_analysis": final_state.get("target_analysis", {}),
        "feature_engineering": final_state.get("feature_engineering", {}),
        "messages": final_state.get("messages", []),
        "solution_history": final_state.get("solution_history", []),
        "current_best_solution": final_state.get("current_best_solution"),
        "total_tokens": final_state.get("total_tokens", 0),
        "execution_time": final_state.get("execution_time", timedelta(0))
    }


def get_generated_code(final_state: MLState) -> dict:
    messages = final_state.get("messages", [])

    for message in reversed(messages):
        if hasattr(message, 'additional_kwargs') and message.additional_kwargs.get("type") == "code_generation":
            return {
                "generated_code": message.additional_kwargs.get("generated_code", ""),
                "pipeline_code": message.additional_kwargs.get("pipeline_code", ""),
                "model_code": message.additional_kwargs.get("model_code", "")
            }
        elif isinstance(message, dict) and message.get("type") == "code_generation":
            return {
                "generated_code": message.get("generated_code", ""),
                "pipeline_code": message.get("pipeline_code", ""),
                "model_code": message.get("model_code", "")
            }

    return {
        "generated_code": "",
        "pipeline_code": "",
        "model_code": ""
    }


def get_execution_results(final_state: MLState) -> dict:
    messages = final_state.get("messages", [])

    for message in reversed(messages):
        if hasattr(message, 'content'):
            if hasattr(message, 'additional_kwargs') and message.additional_kwargs.get("type") == "code_execution":
                return {
                    "execution_status": message.additional_kwargs.get("execution_status", ""),
                    "model_metrics": message.additional_kwargs.get("model_metrics", {}),
                    "execution_logs": message.additional_kwargs.get("execution_logs", ""),
                    "error_details": message.additional_kwargs.get("error_details", ""),
                    "saved_model_path": message.additional_kwargs.get("saved_model_path", "")
                }
        elif isinstance(message, dict) and message.get("type") == "code_execution":
            return {
                "execution_status": message.get("execution_status", ""),
                "model_metrics": message.get("model_metrics", {}),
                "execution_logs": message.get("execution_logs", ""),
                "error_details": message.get("error_details", ""),
                "saved_model_path": message.get("saved_model_path", "")
            }

    return {
        "execution_status": "",
        "model_metrics": {},
        "execution_logs": "",
        "error_details": "",
        "saved_model_path": ""
    }


def get_validation_results(final_state: MLState) -> dict:
    messages = final_state.get("messages", [])

    for message in reversed(messages):
        if hasattr(message, 'content'):
            if hasattr(message, 'additional_kwargs') and message.additional_kwargs.get("type") == "validation":
                return {
                    "validation_status": message.additional_kwargs.get("validation_status", ""),
                    "model_assessment": message.additional_kwargs.get("model_assessment", ""),
                    "improvement_suggestions": message.additional_kwargs.get("improvement_suggestions", []),
                    "performance_analysis": message.additional_kwargs.get("performance_analysis", {}),
                    "requirements_met": message.additional_kwargs.get("requirements_met", {})
                }
        elif isinstance(message, dict) and message.get("type") == "validation":
            return {
                "validation_status": message.get("validation_status", ""),
                "model_assessment": message.get("model_assessment", ""),
                "improvement_suggestions": message.get("improvement_suggestions", []),
                "performance_analysis": message.get("performance_analysis", {}),
                "requirements_met": message.get("requirements_met", {})
            }

    return {
        "validation_status": "",
        "model_assessment": "",
        "improvement_suggestions": [],
        "performance_analysis": {},
        "requirements_met": {}
    }


def get_explanation_results(final_state: MLState) -> dict:
    messages = final_state.get("messages", [])

    for message in reversed(messages):
        if hasattr(message, 'content'):
            if hasattr(message, 'additional_kwargs') and message.additional_kwargs.get("type") == "explanation":
                return {
                    "feature_importance": message.additional_kwargs.get("feature_importance", {}),
                    "model_explanation": message.additional_kwargs.get("model_explanation", ""),
                    "domain_validation": message.additional_kwargs.get("domain_validation", "")
                }
        elif isinstance(message, dict) and message.get("type") == "explanation":
            return {
                "feature_importance": message.get("feature_importance", {}),
                "model_explanation": message.get("model_explanation", ""),
                "domain_validation": message.get("domain_validation", "")
            }

    return {
        "feature_importance": {},
        "model_explanation": "",
        "domain_validation": ""
    }


def get_improvement_results(final_state: MLState) -> dict:
    messages = final_state.get("messages", [])
    improvement_attempts = []

    for message in messages:
        if hasattr(message, 'content'):
            if hasattr(message, 'additional_kwargs') and message.additional_kwargs.get("type") == "improvement":
                improvement_attempts.append({
                    "improvement_plan": message.additional_kwargs.get("improvement_plan", ""),
                    "root_cause_analysis": message.additional_kwargs.get("root_cause_analysis", ""),
                    "recommended_actions": message.additional_kwargs.get("recommended_actions", []),
                    "restart_point": message.additional_kwargs.get("restart_point", ""),
                    "change_focus": message.additional_kwargs.get("change_focus", "")
                })
        elif isinstance(message, dict) and message.get("type") == "improvement":
            improvement_attempts.append({
                "improvement_plan": message.get("improvement_plan", ""),
                "root_cause_analysis": message.get("root_cause_analysis", ""),
                "recommended_actions": message.get("recommended_actions", []),
                "restart_point": message.get("restart_point", ""),
                "change_focus": message.get("change_focus", "")
            })

    return {
        "improvement_attempts": improvement_attempts,
        "total_iterations": final_state.get("iteration_count", 0),
        "max_iterations": final_state.get("max_iterations", 3),
        "improvement_history": final_state.get("improvement_history", []),
        "solution_history": final_state.get("solution_history", []),
        "current_best_solution": final_state.get("current_best_solution")
    }