import json
import re
import time

from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from states.data_state import MLState, ExplanationMessage


def explanation_agent_node(state: MLState) -> MLState:
    time.sleep(3)
    llm = ChatOpenAI(model="gpt-4o", temperature=0)

    validation_results = get_validation_results_from_messages(state.get("messages", []))
    execution_results = get_execution_results_from_messages(state.get("messages", []))

    if validation_results.get("validation_status") != "passed":
        return {
            "data_file_path": state["data_file_path"],
            "data_summary": state["data_summary"],
            "user_objective": state["user_objective"],
            "iteration_count": state.get("iteration_count", 0),
            "max_iterations": state.get("max_iterations", 3),
            "improvement_history": state.get("improvement_history", []),
            "messages": [],
            "data_analysis": state.get("data_analysis", {}),
            "target_analysis": state.get("target_analysis", {}),
            "feature_engineering": state.get("feature_engineering", {}),
        }

    real_feature_importance = execution_results.get('feature_importance', {})
    generated_code = get_generated_code_from_messages(state.get("messages", []))
    actual_model_type = extract_model_type_from_code(generated_code.get('generated_code', ''))

    prompt = f"""
    Explain this successful ML model using REAL feature importance data extracted from the trained model:

    User Objective: {state['user_objective']}

    CONFIRMED MODEL TYPE: {actual_model_type}
    (This is the ACTUAL model that was trained, not a guess)

    Model Performance:
    - Validation Status: {validation_results.get('validation_status', '')}
    - Model Metrics: {execution_results.get('model_metrics', {})}
    - Model Assessment: {validation_results.get('model_assessment', '')}

    REAL FEATURE IMPORTANCE (extracted from the {actual_model_type} model):
    {real_feature_importance}

    Dataset Context:
    - Problem Type: {state.get('target_analysis', {}).get('problem_type', '')}
    - Target Variable: {state.get('target_analysis', {}).get('target_variable', '')}
    - Features: {state.get('data_analysis', {}).get('columns', [])}
    - Data Types: {state.get('data_analysis', {}).get('types', '')}
    - Feature Engineering Plan: {state.get('feature_engineering', {}).get('plan', '')}
    - Encoding Method: {state.get('feature_engineering', {}).get('encoding_method', '')}
    - Scaling Method: {state.get('feature_engineering', {}).get('scaling_method', '')}

    Execution Results:
    - Execution Logs: {execution_results.get('execution_logs', '')}

    Provide comprehensive model explanation using the CONFIRMED model type and REAL feature importance:
    1. Use the actual feature importance scores extracted from the trained {actual_model_type} model
    2. Explain how {actual_model_type} specifically works and why these importance scores make sense for this model type
    3. Validate the importance ranking against domain knowledge and scientific understanding
    4. Do NOT guess or speculate - use only confirmed information

    Return ONLY valid JSON in this exact format:
    {{
        "feature_importance": {real_feature_importance if real_feature_importance else {"note": "No real feature importance available"} },
        "model_explanation": "detailed explanation of how {actual_model_type} specifically works, why it's suitable for this problem, and how it generates these exact importance scores",
        "domain_validation": "analysis of whether the REAL feature importance from {actual_model_type} makes sense from a domain/scientific perspective"
    }}

    IMPORTANT: Use ONLY confirmed information. The model type is {actual_model_type} - do not use words like 'likely', 'probably', 'appears to be'.
    """

    response = llm.invoke([HumanMessage(content=prompt)])
    result = response.content

    print("=== EXPLANATION AGENT RAW RESPONSE ===")
    print(result)
    print("=== END EXPLANATION RESPONSE ===")

    if "```json" in result:
        json_str = result.split("```json")[1].split("```")[0].strip()
    else:
        json_str = result

    parsed_result = json.loads(json_str)

    explanation_message = ExplanationMessage(
        role="assistant",
        content=f"Model explanation completed: {parsed_result['model_explanation'][:100]}...",
        type="explanation",
        feature_importance=parsed_result["feature_importance"],
        model_explanation=parsed_result["model_explanation"],
        domain_validation=parsed_result["domain_validation"]
    )

    print("=== EXPLANATION AGENT RESULTS ===")
    print(f"Feature Importance: {parsed_result['feature_importance']}")
    print(f"Model Explanation: {parsed_result['model_explanation']}")
    print(f"Domain Validation: {parsed_result['domain_validation']}")
    print("=== END EXPLANATION RESULTS ===")

    return {
        "data_file_path": state["data_file_path"],
        "data_summary": state["data_summary"],
        "user_objective": state["user_objective"],
        "iteration_count": state.get("iteration_count", 0),
        "max_iterations": state.get("max_iterations", 3),
        "improvement_history": state.get("improvement_history", []),
        "messages": [explanation_message],
        "data_analysis": state.get("data_analysis", {}),
        "target_analysis": state.get("target_analysis", {}),
        "feature_engineering": state.get("feature_engineering", {}),
    }


def extract_model_type_from_code(code: str) -> str:
    if "RandomForestClassifier" in code:
        return "Random Forest Classifier"
    elif "LogisticRegression" in code:
        return "Logistic Regression"
    elif "DecisionTreeClassifier" in code:
        return "Decision Tree Classifier"
    elif "SVC" in code or "SVM" in code:
        return "Support Vector Machine"
    elif "GradientBoostingClassifier" in code:
        return "Gradient Boosting Classifier"
    elif "LinearRegression" in code:
        return "Linear Regression"
    elif "RandomForestRegressor" in code:
        return "Random Forest Regressor"
    else:
        return "Unknown Model Type"


def get_generated_code_from_messages(messages) -> dict:
    for message in reversed(messages):
        if hasattr(message, 'content'):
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
    return {"generated_code": "", "pipeline_code": "", "model_code": ""}


def get_validation_results_from_messages(messages) -> dict:
    for message in reversed(messages):
        if hasattr(message, 'content'):
            if hasattr(message, 'additional_kwargs') and message.additional_kwargs.get("type") == "validation":
                return {
                    "validation_status": message.additional_kwargs.get("validation_status", ""),
                    "model_assessment": message.additional_kwargs.get("model_assessment", ""),
                    "performance_analysis": message.additional_kwargs.get("performance_analysis", {}),
                    "requirements_met": message.additional_kwargs.get("requirements_met", {})
                }
        elif isinstance(message, dict) and message.get("type") == "validation":
            return {
                "validation_status": message.get("validation_status", ""),
                "model_assessment": message.get("model_assessment", ""),
                "performance_analysis": message.get("performance_analysis", {}),
                "requirements_met": message.get("requirements_met", {})
            }
    return {}


def get_execution_results_from_messages(messages) -> dict:
    for message in reversed(messages):
        if hasattr(message, 'content'):
            if hasattr(message, 'additional_kwargs') and message.additional_kwargs.get("type") == "code_execution":
                return {
                    "execution_status": message.additional_kwargs.get("execution_status", ""),
                    "model_metrics": message.additional_kwargs.get("model_metrics", {}),
                    "execution_logs": message.additional_kwargs.get("execution_logs", ""),
                    "error_details": message.additional_kwargs.get("error_details", ""),
                    "feature_importance": message.additional_kwargs.get("feature_importance", {})
                }
        elif isinstance(message, dict) and message.get("type") == "code_execution":
            return {
                "execution_status": message.get("execution_status", ""),
                "model_metrics": message.get("model_metrics", {}),
                "execution_logs": message.get("execution_logs", ""),
                "error_details": message.get("error_details", ""),
                "feature_importance": message.get("feature_importance", {})
            }
    return {}