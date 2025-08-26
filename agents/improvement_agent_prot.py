import json
import time
from datetime import datetime

from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from states.data_state import MLState, ImprovementMessage, SolutionSnapshot
from utils.extract_text import extract_algorithm_from_code, get_execution_results_from_messages


def improvement_agent_node(state: MLState) -> MLState:
    time.sleep(3)
    llm = ChatOpenAI(model="gpt-4o", temperature=0)

    validation_results = get_validation_results_from_messages(state.get("messages", []))
    execution_results = get_execution_results_from_messages(state.get("messages", []))

    current_iteration = state.get("iteration_count", 0)
    max_iterations = state.get("max_iterations", 3)
    improvement_history = state.get("improvement_history", [])
    solution_history = state.get("solution_history", [])
    current_best = state.get("current_best_solution")

    current_accuracy = execution_results.get("model_metrics", {}).get("accuracy", 0)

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
        return create_return_state(state, existing_messages + [improvement_message], solution_history, current_best)

    solution_context = build_solution_history_context(solution_history, current_best, current_accuracy)

    prompt = f"""
You are a strategic ML improvement agent with solution tracking capabilities.

CURRENT SITUATION:
- Current Accuracy: {current_accuracy}%
- Current Iteration: {current_iteration + 1}/{max_iterations}

SOLUTION HISTORY CONTEXT:
{solution_context}

User objective: {state['user_objective']}

STRATEGIC DECISION RULES:
1. If current accuracy > best_ever_accuracy: SUCCESS - plan next single focused improvement
2. If current accuracy < best_ever_accuracy - 0.03: FAILURE - rollback to best solution + targeted fix
3. If marginal change: Continue with different single focused approach

    SINGLE CHANGE FOCUS OPTIONS (choose only ONE):
- "hyperparameter_tuning": Only optimize model hyperparameters → restart at code_generator_agent
- "feature_engineering_method": Only change encoding/scaling approach → restart at feature_agent
- "feature_selection": Only optimize which features to use → restart at feature_agent
- "model_algorithm": Only change the ML algorithm → restart at code_generator_agent
- "class_balancing": Only address class imbalance → restart at feature_agent
- "rollback_and_tune": Return to best solution + minor optimization → restart at feature_agent
- "data_preprocessing": Only change data cleaning/preprocessing → restart at data_agent

Your task: Analyze the situation and recommend exactly ONE focused change.

Return ONLY valid JSON:
{{
    "improvement_plan": "Strategic plan focusing on exactly one aspect",
    "root_cause_analysis": "Why current performance is at this level and what single change will help",
    "recommended_actions": ["One specific action to take"],
    "restart_point": "data_agent | target_agent | feature_agent | code_generator_agent | END",
    "change_focus": "one of the focus options above"
}}

CRITICAL: Choose exactly ONE change focus. The restart_point must be the correct agent node name that handles your chosen change_focus.
"""

    response = llm.invoke([HumanMessage(content=prompt)])
    result = response.content

    if "```json" in result:
        json_str = result.split("```json")[1].split("```")[0].strip()
    else:
        json_str = result

    parsed_result = json.loads(json_str)

    updated_solution_history = state.get("solution_history", [])
    updated_best_solution = state.get("current_best_solution")

    print(f"=== IMPROVEMENT AGENT DEBUG ===")
    print(f"Current accuracy: {current_accuracy}")
    print(f"Current iteration: {current_iteration}")
    print(f"Existing snapshots: {len(updated_solution_history)}")
    print(f"Best solution: {updated_best_solution.get('accuracy', 'None') if updated_best_solution else 'None'}%")
    print("=== END IMPROVEMENT DEBUG ===")

    improvement_message = ImprovementMessage(
        role="assistant",
        content=f"Improvement plan: {parsed_result['change_focus']} - {parsed_result['improvement_plan'][:100]}...",
        type="improvement",
        improvement_plan=parsed_result["improvement_plan"],
        root_cause_analysis=parsed_result["root_cause_analysis"],
        recommended_actions=parsed_result["recommended_actions"],
        restart_point=parsed_result["restart_point"],
        change_focus=parsed_result["change_focus"]
    )

    updated_history = improvement_history + [
        f"Iteration {current_iteration + 1}: {current_accuracy}% - Focus: {parsed_result['change_focus']}"]

    existing_messages = state.get("messages", [])
    return create_return_state(state, existing_messages + [improvement_message], updated_solution_history,
                               updated_best_solution, updated_history, parsed_result["change_focus"])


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


def build_solution_history_context(solution_history: list, current_best: dict, current_accuracy: float) -> str:
    if not solution_history:
        return "No previous solutions to compare with. This is the first iteration."

    context_parts = []
    context_parts.append("SOLUTION PERFORMANCE HISTORY:")

    for solution in solution_history:
        status_indicator = "🏆" if current_best and solution["iteration"] == current_best["iteration"] else "📊"
        context_parts.append(
            f"{status_indicator} Iteration {solution['iteration']}: {solution['accuracy']:.3f} accuracy - {solution['status']}")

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





def create_return_state(state: MLState, messages: list, solution_history: list, best_solution: dict,
                        improvement_history: list = None, change_focus: str = None) -> dict:
    if improvement_history is None:
        improvement_history = state.get("improvement_history", [])

    print(f"=== CREATE RETURN STATE DEBUG ===")
    print(f"Solution history length: {len(solution_history)}")
    print(f"Best solution: {best_solution.get('accuracy', 'None') if best_solution else 'None'}")
    print(f"Change focus: {change_focus}")
    print("=== END RETURN STATE DEBUG ===")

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
        "feature_engineering": state.get("feature_engineering", {}),
        "solution_history": solution_history,
        "current_best_solution": best_solution,
        "change_focus": change_focus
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
