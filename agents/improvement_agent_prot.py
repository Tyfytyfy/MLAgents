import json
import time

from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from states.data_state import MLState, ImprovementMessage


def improvement_agent_node(state: MLState) -> MLState:
    time.sleep(3)
    llm = ChatOpenAI(model="gpt-4o", temperature=0)

    validation_results = get_validation_results_from_messages(state.get("messages", []))
    execution_results = get_execution_results_from_messages(state.get("messages", []))

    current_iteration = state.get("iteration_count", 0)
    max_iterations = state.get("max_iterations", 5)
    improvement_history = state.get("improvement_history", [])

    if current_iteration >= max_iterations:
        improvement_message = ImprovementMessage(
            role="assistant",
            content=f"Maximum iterations ({max_iterations}) reached. Stopping improvement attempts.",
            type="improvement",
            improvement_plan="Maximum iteration limit reached",
            root_cause_analysis="Could not achieve satisfactory results within iteration limit",
            recommended_actions=["Manual review required", "Consider different approach"],
            restart_point="END"
        )
        return {
            "data_file_path": state["data_file_path"],
            "data_summary": state["data_summary"],
            "user_objective": state["user_objective"],
            "iteration_count": current_iteration,
            "max_iterations": max_iterations,
            "improvement_history": improvement_history,
            "messages": [improvement_message],
            "data_analysis": state.get("data_analysis", {}),
            "target_analysis": state.get("target_analysis", {}),
            "feature_engineering": state.get("feature_engineering", {}),
        }

    prompt = f"""
You are an expert Machine Learning diagnostician. Your task is to analyze a failed or underperforming ML model run and create a precise and effective improvement plan.

ANALYSIS CONTEXT:
- User Objective: {state['user_objective']}
- Current Iteration: {current_iteration + 1}/{max_iterations}
- Previous Improvement History: {improvement_history}
- Validation Results: {validation_results}
- Execution Results: {execution_results}
- Current State:
  - Data Analysis: {state.get('data_analysis', {})}
  - Target Analysis: {state.get('target_analysis', {})}
  - Feature Engineering Plan: {state.get('feature_engineering', {})}

YOUR TASK - DETERMINE AN IMPROVEMENT STRATEGY:
1.  **Root Cause Analysis**: Precisely identify the single most likely reason for the failure or underperformance. Was it a code error (e.g., `ImportError`, `KeyError`), poor model performance (low accuracy), or a data issue?
2.  **Propose Focused Actions**: Recommend a set of clear, actionable steps to fix the identified root cause.
    -   **IMPORTANT**: Propose the simplest, most direct change. Avoid suggesting multiple complex changes at once. For example, if accuracy is low, suggest trying a more powerful model OR adding a new feature, but not both at the same time. This incremental approach is more robust.
3.  **Determine Restart Point**: Based on your analysis, choose the most logical agent to restart the workflow from. Use the guidelines below.

Return ONLY a valid JSON object in the following format:
{{
    "improvement_plan": "A concise, high-level summary of the plan.",
    "root_cause_analysis": "A detailed but clear explanation of the primary reason for failure.",
    "recommended_actions": ["A specific, incremental action to take.", "Another specific action if necessary."],
    "restart_point": "data_agent | target_agent | feature_agent | code_generator_agent | END"
}}

RESTART POINT GUIDELINES:
- "data_agent": Choose if the core issue is with the raw data itself (e.g., imbalanced classes, new understanding of data types).
- "target_agent": Choose only if the target variable or problem type (classification/regression) was fundamentally misunderstood.
- "feature_agent": Choose if the feature engineering **plan** is flawed or needs enhancement (e.g., poor choice of scaling, needs new features). This is for changing the *strategy*.
- "code_generator_agent": Choose if the feature engineering plan was reasonable, but the Python **implementation** was buggy (e.g., `ImportError`, syntax error, logical error in a Pipeline). This is for fixing the *code*, not the strategy.
- "END": Choose if the problem seems unsolvable or the iteration limit is reached.
"""

    response = llm.invoke([HumanMessage(content=prompt)])
    result = response.content

    if "```json" in result:
        json_str = result.split("```json")[1].split("```")[0].strip()
    else:
        json_str = result

    parsed_result = json.loads(json_str)

    improvement_message = ImprovementMessage(
        role="assistant",
        content=f"Improvement plan generated: {parsed_result['improvement_plan'][:100]}...",
        type="improvement",
        improvement_plan=parsed_result["improvement_plan"],
        root_cause_analysis=parsed_result["root_cause_analysis"],
        recommended_actions=parsed_result["recommended_actions"],
        restart_point=parsed_result["restart_point"]
    )

    updated_history = improvement_history + [
        f"Iteration {current_iteration + 1}: {parsed_result['root_cause_analysis'][:100]}"]

    return {
        "data_file_path": state["data_file_path"],
        "data_summary": state["data_summary"],
        "user_objective": state["user_objective"],
        "iteration_count": current_iteration + 1,
        "max_iterations": max_iterations,
        "improvement_history": updated_history,
        "messages": [improvement_message],
        "data_analysis": state.get("data_analysis", {}),
        "target_analysis": state.get("target_analysis", {}),
        "feature_engineering": state.get("feature_engineering", {}),
    }


def get_validation_results_from_messages(messages) -> dict:
    for message in reversed(messages):
        if hasattr(message, 'additional_kwargs') and message.additional_kwargs.get("type") == "validation":
            return {
                "validation_status": message.additional_kwargs.get("validation_status", ""),
                "model_assessment": message.additional_kwargs.get("model_assessment", ""),
                "improvement_suggestions": message.additional_kwargs.get("improvement_suggestions", []),
                "performance_analysis": message.additional_kwargs.get("performance_analysis", {}),
                "requirements_met": message.additional_kwargs.get("requirements_met", {})
            }
        elif isinstance(message, dict) and message.get("type") == "validation":
            return message
    return {}


def get_execution_results_from_messages(messages) -> dict:
    for message in reversed(messages):
        if hasattr(message, 'additional_kwargs') and message.additional_kwargs.get("type") == "code_execution":
            return {
                "execution_status": message.additional_kwargs.get("execution_status", ""),
                "model_metrics": message.additional_kwargs.get("model_metrics", {}),
                "execution_logs": message.additional_kwargs.get("execution_logs", ""),
                "error_details": message.additional_kwargs.get("error_details", "")
            }
        elif isinstance(message, dict) and message.get("type") == "code_execution":
            return message
    return {}