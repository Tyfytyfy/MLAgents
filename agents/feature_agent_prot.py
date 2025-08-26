import json

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from states.data_state import MLState, FeatureEngineeringMessage
from utils.data_utils import get_data_for_llm_analysis

load_dotenv()

def feature_agent_node(state: MLState) -> MLState:
    llm = ChatOpenAI(model="gpt-4o", temperature=0)

    data_analysis = state.get("data_analysis", {})
    target_analysis = state.get("target_analysis", {})
    data_for_analysis = get_data_for_llm_analysis(state['data_summary'])

    improvement_context = get_improvement_context(state)
    current_iteration = state.get("iteration_count", 0)

    print("=== FEATURE AGENT DEBUG ===")
    print(f"Current iteration: {current_iteration}")
    print(f"Improvement context: {improvement_context}")
    print("=== END FEATURE DEBUG ===")

    if current_iteration > 0 and improvement_context:
        prompt = f"""
PREVIOUS MODEL FAILED - ITERATION {current_iteration}

{improvement_context}

User objective: {state['user_objective']}
Data profile: {data_analysis.get('profile', '')}
Available columns: {data_analysis.get('columns', [])}
Target variable: {target_analysis.get('target_variable', '')}

You MUST implement completely different feature engineering strategy than before.
Based on the failure analysis above, create a new approach that addresses the specific issues mentioned.

Return ONLY valid JSON:
{{
    "feature_plan": "completely different strategy from previous failed attempts",
    "preprocessing_steps": ["new_step1", "new_step2", "new_step3"],
    "encoding_method": "specific encoding method",
    "scaling_method": "different scaling method than before", 
    "features_to_drop": ["feature1", "feature2"]
}}
"""
    else:
        prompt = f"""
Plan feature engineering for this machine learning project:

User objective: {state['user_objective']}
Data profile: {data_analysis.get('profile', '')}
Available columns: {data_analysis.get('columns', [])}
Data types: {data_analysis.get('types', '')}
Missing data info: {data_analysis.get('missing', '')}
Target variable: {target_analysis.get('target_variable', '')}
Problem type: {target_analysis.get('problem_type', '')}

Dataset details:
{data_for_analysis}

Perform:
1. Propose preprocessing that supports user objective
2. Choose encoding method for categorical variables
3. Choose scaling method for numerical variables
4. Identify features to drop

Return ONLY valid JSON:
{{
    "feature_plan": "overall strategy",
    "preprocessing_steps": ["step1", "step2", "step3"],
    "encoding_method": "specific encoding method",
    "scaling_method": "specific scaling method", 
    "features_to_drop": ["feature1", "feature2"]
}}
"""

    response = llm.invoke([HumanMessage(content=prompt)])
    result = response.content

    print("=== FEATURE AGENT RAW RESPONSE ===")
    print(result)
    print("=== END FEATURE RESPONSE ===")

    if "```json" in result:
        json_str = result.split("```json")[1].split("```")[0].strip()
    else:
        json_str = result

    try:
        parsed_result = json.loads(json_str)
    except json.JSONDecodeError as e:
        print(f"JSON parsing error: {e}")
        print(f"Raw JSON string: {json_str}")

        clean_json = clean_json_response(json_str)
        print(f"Cleaned JSON: {clean_json}")

        parsed_result = json.loads(clean_json)

    feature_message = FeatureEngineeringMessage(
        role="assistant",
        content=f"Feature engineering completed: {json.dumps(parsed_result)}",
        type="feature_engineering",
        feature_plan=parsed_result["feature_plan"],
        preprocessing_steps=parsed_result["preprocessing_steps"],
        encoding_method=parsed_result["encoding_method"],
        scaling_method=parsed_result["scaling_method"],
        features_to_drop=parsed_result["features_to_drop"]
    )

    existing_messages = state.get("messages", [])

    return {
        "data_file_path": state["data_file_path"],
        "data_summary": state["data_summary"],
        "user_objective": state["user_objective"],
        "iteration_count": state.get("iteration_count", 0),
        "max_iterations": state.get("max_iterations", 3),
        "improvement_history": state.get("improvement_history", []),
        "messages": existing_messages + [feature_message],
        "data_analysis": state.get("data_analysis", {}),
        "target_analysis": state.get("target_analysis", {}),
        "feature_engineering": {
            "plan": parsed_result["feature_plan"],
            "preprocessing_steps": parsed_result["preprocessing_steps"],
            "encoding_method": parsed_result["encoding_method"],
            "scaling_method": parsed_result["scaling_method"],
            "features_to_drop": parsed_result["features_to_drop"]
        },
        "solution_history": [],
        "current_best_solution": None,
        "change_focus": None
    }


def clean_json_response(json_str: str) -> str:
    import re

    json_str = re.sub(r'//.*', '', json_str)
    json_str = re.sub(r'/\*.*?\*/', '', json_str, flags=re.DOTALL)
    json_str = re.sub(r'\s+', ' ', json_str)
    json_str = json_str.strip()

    return json_str


def get_improvement_context(state: MLState) -> str:
    messages = state.get("messages", [])
    current_iteration = state.get("iteration_count", 0)

    if current_iteration == 0:
        return ""

    context = f"PREVIOUS FAILURE ANALYSIS - ITERATION {current_iteration}:\n\n"

    execution_results = []
    improvement_actions = []
    validation_results = []
    error_details = []

    for message in reversed(messages):
        msg_data = None

        if hasattr(message, 'additional_kwargs'):
            msg_data = message.additional_kwargs
        elif isinstance(message, dict):
            msg_data = message

        if not msg_data:
            continue

        msg_type = msg_data.get("type")

        if msg_type == "code_execution":
            metrics = msg_data.get("model_metrics", {})
            error = msg_data.get("error_details", "")
            status = msg_data.get("execution_status", "")

            if metrics:
                execution_results.append(f"Status: {status}, Metrics: {metrics}")
            if error:
                error_details.append(error)

        elif msg_type == "validation":
            assessment = msg_data.get("model_assessment", "")
            suggestions = msg_data.get("improvement_suggestions", [])

            if assessment:
                validation_results.append(assessment)
            if suggestions:
                improvement_actions.extend(suggestions)

        elif msg_type == "improvement":
            actions = msg_data.get("recommended_actions", [])
            root_cause = msg_data.get("root_cause_analysis", "")

            if root_cause:
                validation_results.append(root_cause)
            if actions:
                improvement_actions.extend(actions)

    if execution_results:
        context += f"PREVIOUS EXECUTION RESULTS:\n{execution_results[0]}\n\n"

    if error_details:
        context += f"ERROR DETAILS:\n{error_details[0]}\n\n"

    if validation_results:
        context += f"FAILURE ANALYSIS:\n{validation_results[0]}\n\n"

    if improvement_actions:
        context += "REQUIRED CHANGES:\n"
        for i, action in enumerate(improvement_actions[:5], 1):
            context += f"{i}. {action}\n"
        context += "\n"

    context += "CRITICAL: You must use COMPLETELY DIFFERENT approach than what failed before!\n"

    return context
