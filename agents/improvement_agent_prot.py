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
    max_iterations = state.get("max_iterations", 3)
    improvement_history = state.get("improvement_history", [])

    print("=== IMPROVEMENT AGENT DEBUG ===")
    print(f"Current iteration: {current_iteration}")
    print(f"Max iterations: {max_iterations}")
    print(f"Validation results: {validation_results}")
    print(f"Execution results: {execution_results}")
    print("=== END IMPROVEMENT DEBUG ===")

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

        existing_messages = state.get("messages", [])

        return {
            "data_file_path": state["data_file_path"],
            "data_summary": state["data_summary"],
            "user_objective": state["user_objective"],
            "iteration_count": current_iteration,
            "max_iterations": max_iterations,
            "improvement_history": improvement_history,
            "messages": existing_messages + [improvement_message],
            "data_analysis": state.get("data_analysis", {}),
            "target_analysis": state.get("target_analysis", {}),
            "feature_engineering": state.get("feature_engineering", {}),
        }

    current_accuracy = execution_results.get("model_metrics", {}).get("accuracy", 0)
    accuracy_history = get_accuracy_history(state.get("messages", []))

    prompt = f"""
You are an aggressive ML performance optimizer. You must achieve 80% accuracy on wine quality classification.

CURRENT SITUATION:
- Current Accuracy: {current_accuracy}%
- Target: 80% (GAP: {80 - current_accuracy:.1f}%)
- Accuracy History: {accuracy_history}
- Iteration: {current_iteration + 1}/{max_iterations}

ESCALATION STRATEGY - Choose based on accuracy gap:

**GAP >15% (Accuracy <65%)**: FUNDAMENTAL OVERHAUL NEEDED
- Switch to completely different algorithm family (XGBoost, LightGBM, Neural Networks)
- Reconsider target variable (maybe binary classification good/bad wine instead of multiclass)
- Restart from data_agent to check class distribution and rebalancing

**GAP 10-15% (Accuracy 65-70%)**: ALGORITHM + ENGINEERING 
- Switch to powerful ensemble methods (XGBoost, CatBoost, LightGBM)
- Advanced feature engineering (polynomial degree 3, interaction terms)
- Class balancing with SMOTE or similar techniques

**GAP 5-10% (Accuracy 70-75%)**: OPTIMIZATION + FEATURES
- Hyperparameter optimization with extensive grid search
- Feature selection with advanced techniques (mutual information, SHAP)
- Ensemble multiple models (RandomForest + XGBoost + LightGBM)

**GAP <5% (Accuracy 75-80%)**: FINE-TUNING
- Intensive hyperparameter tuning
- Advanced preprocessing (outlier detection, feature scaling variations)
- Model stacking and blending

CRITICAL RULES:
1. NEVER repeat the same approach - each iteration must be significantly different
2. If accuracy hasn't improved by 3%+ in last 2 iterations, change algorithm family
3. For gaps >10%, consider target_agent restart to check if problem formulation is wrong
4. Be AGGRESSIVE - make big changes, not incremental tweaks

Current gap is {80 - current_accuracy:.1f}%. Based on this, recommend the appropriate escalation level.

Return ONLY valid JSON:
{{
    "improvement_plan": "Aggressive plan targeting the specific accuracy gap",
    "root_cause_analysis": "Why current accuracy is stuck at this level and what major change is needed",
    "recommended_actions": [
        "Specific aggressive action 1", 
        "Specific aggressive action 2", 
        "Specific aggressive action 3"
    ],
    "restart_point": "data_agent | target_agent | feature_agent | code_generator_agent | END"
}}

RESTART LOGIC:
- data_agent: If class imbalance suspected or need data rebalancing
- target_agent: If accuracy <70% and need to consider binary classification  
- feature_agent: If need completely different feature engineering strategy
- code_generator_agent: If feature strategy is OK but need different algorithm
- END: Only if max iterations reached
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
        f"Iteration {current_iteration + 1}: {current_accuracy}% - {parsed_result['root_cause_analysis'][:100]}"]

    existing_messages = state.get("messages", [])

    return {
        "data_file_path": state["data_file_path"],
        "data_summary": state["data_summary"],
        "user_objective": state["user_objective"],
        "iteration_count": current_iteration + 1,
        "max_iterations": max_iterations,
        "improvement_history": updated_history,
        "messages": existing_messages + [improvement_message],
        "data_analysis": state.get("data_analysis", {}),
        "target_analysis": state.get("target_analysis", {}),
        "feature_engineering": state.get("feature_engineering", {}),
    }


def get_accuracy_history(messages) -> list:
    accuracy_history = []

    for message in messages:
        msg_data = None

        if hasattr(message, 'additional_kwargs'):
            msg_data = message.additional_kwargs
        elif isinstance(message, dict):
            msg_data = message

        if msg_data and msg_data.get("type") == "code_execution":
            metrics = msg_data.get("model_metrics", {})
            if "accuracy" in metrics:
                accuracy_history.append(metrics["accuracy"])

    return accuracy_history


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


def get_execution_results_from_messages(messages) -> dict:
    for message in reversed(messages):
        msg_data = None

        if hasattr(message, 'additional_kwargs'):
            msg_data = message.additional_kwargs
        elif isinstance(message, dict):
            msg_data = message

        if msg_data and msg_data.get("type") == "code_execution":
            return {
                "execution_status": msg_data.get("execution_status", ""),
                "model_metrics": msg_data.get("model_metrics", {}),
                "execution_logs": msg_data.get("execution_logs", ""),
                "error_details": msg_data.get("error_details", "")
            }
    return {}