from datetime import timedelta

from langgraph.constants import END
from langgraph.graph import StateGraph

from agents.code_execution_agent import code_executor_agent_node
from agents.explanation_agent import explanation_agent_node
from agents.improvement_agent import improvement_agent_node
from agents.question_generation_agent import question_generator_agent_node
from agents.search_agent import research_executor_agent_node
from agents.search_validator_agent import search_validator_agent_node
from agents.validation_agent import validation_agent_node
from agents.debugger_agent import debugger_agent_node
from states.data_state import MLState
from agents.data_agent import data_agent_node
from agents.target_agent import target_agent_node
from agents.feature_agent import feature_agent_node
from agents.code_generator_agent import code_generator_agent_node


def _get_msg_data(message) -> dict | None:
    if hasattr(message, 'additional_kwargs'):
        return message.additional_kwargs
    if isinstance(message, dict):
        return message
    return None


def route_after_execution(state: MLState) -> str:
    messages = state.get("messages", [])

    print("=== DEBUG: EXECUTION ROUTING ===")

    for message in reversed(messages):
        data = _get_msg_data(message)
        if not data or data.get("type") != "code_execution":
            continue

        status = data.get("execution_status", "")

        if status != "error":
            print("-> Execution PASSED. Routing to validation_agent")
            return "validation_agent"

        debug_count = state.get("debug_count", 0)
        max_debug = state.get("max_debug_attempts", 3)

        print(f"-> Execution FAILED. debug_count={debug_count}/{max_debug}")

        if debug_count >= max_debug:
            print(f"-> Debug cap reached. Routing to improvement_agent")
            return "improvement_agent"

        print("-> Routing to debugger_agent")
        return "debugger_agent"

    print("-> No execution status found. Defaulting to validation_agent")
    return "validation_agent"


def route_after_validation(state: MLState) -> str:
    messages = state.get("messages", [])

    print("=== DEBUG: VALIDATION ROUTING ===")
    print(f"Total messages: {len(messages)}")

    for message in reversed(messages):
        data = _get_msg_data(message)
        if not data or data.get("type") != "validation":
            continue

        status = data.get("validation_status", "")
        print(f"Found validation status: {status}")

        if status == "passed":
            print("-> Routing to question_generator_agent")
            return "question_generator_agent"
        elif status in ["failed", "needs_improvement"]:
            print("-> Routing to improvement_agent")
            return "improvement_agent"
        else:
            print(f"-> Unknown status '{status}', ending")
            return END

    print("-> No validation message found, ending")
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
        data = _get_msg_data(message)
        if not data or data.get("type") != "improvement":
            continue

        restart_point = data.get("restart_point", "END")
        print(f"Found restart point: {restart_point}")
        return restart_point

    print("No improvement message found, ending")
    return END


def create_ml_workflow(with_explanation: bool = False):
    workflow = StateGraph(MLState)

    workflow.add_node('data_agent', data_agent_node)
    workflow.add_node('target_agent', target_agent_node)
    workflow.add_node('feature_agent', feature_agent_node)
    workflow.add_node('code_generator_agent', code_generator_agent_node)
    workflow.add_node('code_executor_agent', code_executor_agent_node)
    workflow.add_node('debugger_agent', debugger_agent_node)
    workflow.add_node('validation_agent', validation_agent_node)
    workflow.add_node('improvement_agent', improvement_agent_node)

    workflow.set_entry_point('data_agent')
    workflow.add_edge('data_agent', 'target_agent')
    workflow.add_edge('target_agent', 'feature_agent')
    workflow.add_edge('feature_agent', 'code_generator_agent')
    workflow.add_edge('code_generator_agent', 'code_executor_agent')

    workflow.add_conditional_edges(
        'code_executor_agent',
        route_after_execution,
        {
            'debugger_agent': 'debugger_agent',
            'validation_agent': 'validation_agent',
            'improvement_agent': 'improvement_agent',
        }
    )

    workflow.add_edge('debugger_agent', 'code_executor_agent')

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
        data = _get_msg_data(message)
        if data and data.get("type") == "code_generation":
            return {
                "generated_code": data.get("generated_code", ""),
                "pipeline_code": data.get("pipeline_code", ""),
                "model_code": data.get("model_code", "")
            }

    return {"generated_code": "", "pipeline_code": "", "model_code": ""}


def get_execution_results(final_state: MLState) -> dict:
    messages = final_state.get("messages", [])

    for message in reversed(messages):
        data = _get_msg_data(message)
        if data and data.get("type") == "code_execution":
            return {
                "execution_status": data.get("execution_status", ""),
                "model_metrics": data.get("model_metrics", {}),
                "execution_logs": data.get("execution_logs", ""),
                "error_details": data.get("error_details", ""),
                "saved_model_path": data.get("saved_model_path", "")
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
        data = _get_msg_data(message)
        if data and data.get("type") == "validation":
            return {
                "validation_status": data.get("validation_status", ""),
                "model_assessment": data.get("model_assessment", ""),
                "improvement_suggestions": data.get("improvement_suggestions", []),
                "performance_analysis": data.get("performance_analysis", {}),
                "requirements_met": data.get("requirements_met", {})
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
        data = _get_msg_data(message)
        if data and data.get("type") == "explanation":
            return {
                "feature_importance": data.get("feature_importance", {}),
                "model_explanation": data.get("model_explanation", ""),
                "domain_validation": data.get("domain_validation", "")
            }

    return {"feature_importance": {}, "model_explanation": "", "domain_validation": ""}


def get_improvement_results(final_state: MLState) -> dict:
    messages = final_state.get("messages", [])
    improvement_attempts = []

    for message in messages:
        data = _get_msg_data(message)
        if data and data.get("type") == "improvement":
            improvement_attempts.append({
                "improvement_plan": data.get("improvement_plan", ""),
                "root_cause_analysis": data.get("root_cause_analysis", ""),
                "recommended_actions": data.get("recommended_actions", []),
                "restart_point": data.get("restart_point", ""),
                "change_focus": data.get("change_focus", "")
            })

    return {
        "improvement_attempts": improvement_attempts,
        "total_iterations": final_state.get("iteration_count", 0),
        "max_iterations": final_state.get("max_iterations", 3),
        "improvement_history": final_state.get("improvement_history", []),
        "solution_history": final_state.get("solution_history", []),
        "current_best_solution": final_state.get("current_best_solution")
    }