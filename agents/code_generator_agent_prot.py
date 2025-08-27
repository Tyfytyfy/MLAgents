import json

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from states.data_state import MLState, CodeGenerationMessage

load_dotenv()


def code_generator_agent_node(state: MLState) -> MLState:
    llm = ChatOpenAI(model="gpt-4o", temperature=0.1)

    data_analysis = state.get("data_analysis", {})
    target_analysis = state.get("target_analysis", {})
    feature_engineering = state.get("feature_engineering", {})

    improvement_context = get_improvement_context(state)
    current_iteration = state.get("iteration_count", 0)

    print("=== CODE GENERATOR DEBUG ===")
    print(f"Current iteration: {current_iteration}")
    print(f"Improvement context length: {len(improvement_context)}")
    print(f"Feature engineering plan: {feature_engineering.get('plan', 'None')}")
    print("=== END CODE GENERATOR DEBUG ===")

    if current_iteration > 0 and improvement_context:
        prompt = f"""
You are an expert Python programmer specializing in machine-learning pipelines. Your task is to fix a failed ML pipeline.

CRITICAL CONTEXT FROM PREVIOUS FAILED RUN - ITERATION {current_iteration}:
{improvement_context}

A new feature engineering plan has been created based on the failure analysis. Your goal is to generate a new, corrected Python script that successfully implements this plan.

DATA TO USE:
- COLUMNS: {data_analysis.get('columns')}
- TARGET: {target_analysis.get('target_variable')}

NEW FEATURE ENGINEERING PLAN TO IMPLEMENT:
- Plan: {feature_engineering.get('plan', '')}
- Preprocessing Steps: {feature_engineering.get('preprocessing_steps', [])}
- Scaling Method: {feature_engineering.get('scaling_method', '')}
- Encoding Method: {feature_engineering.get('encoding_method', '')}
- Features to Drop: {feature_engineering.get('features_to_drop', [])}

MANDATORY INSTRUCTIONS FOR FIXING THE CODE:
1. Analyze and Implement: Carefully read the failure analysis and implement the new feature engineering plan that addresses these issues.
2. Logical Order: When building a scikit-learn Pipeline, ensure that any step requiring specific columns is placed BEFORE any step that might remove or transform those columns.
3. Complete Script: The code must be a single, runnable Python script that loads 'data.csv', trains a model, and prints the final accuracy.
4. Use Specified Methods: You must use the exact methods specified in the NEW FEATURE ENGINEERING PLAN.
5. Different Approach: Based on the failure analysis, implement a significantly different approach than what failed.

Return ONLY a valid JSON object in the following format:
{{
    "generated_code": "The complete, corrected, and runnable Python script as a single string.",
    "pipeline_code": "The part of the script that defines the scikit-learn preprocessing pipeline.",
    "model_code": "The part of the script that trains the model and makes predictions."
}}
"""
    else:
        prompt = f"""
You are an expert Python programmer specializing in machine-learning pipelines. Your task is to create an ML pipeline.

User objective: {state['user_objective']}
Target Variable: {target_analysis.get('target_variable', 'quality')}

FEATURE ENGINEERING REQUIREMENTS:
- Feature Plan: {feature_engineering.get('plan', '')}
- Preprocessing Steps: {feature_engineering.get('preprocessing_steps', [])}
- Scaling Method: {feature_engineering.get('scaling_method', 'StandardScaler')}
- Encoding Method: {feature_engineering.get('encoding_method', '')}
- Features to Drop: {feature_engineering.get('features_to_drop', [])}

MANDATORY INSTRUCTIONS:
1. Implement the Plan: You must implement the feature engineering plan exactly as specified.
2. Use Specified Methods: Use {feature_engineering.get('scaling_method', 'StandardScaler')} for scaling, implement all preprocessing steps {feature_engineering.get('preprocessing_steps', [])}, and drop the specified features {feature_engineering.get('features_to_drop', [])}.
3. Generate a Complete Script: The code must be a single, runnable Python script that loads 'data.csv' and prints the final model accuracy.

Return ONLY a valid JSON object in the following format:
{{
    "generated_code": "A complete Python script that implements the feature engineering requirements.",
    "pipeline_code": "The part of the script that defines the scikit-learn preprocessing pipeline.",
    "model_code": "The part of the script that trains the model and makes predictions."
}}
"""

    response = llm.invoke([HumanMessage(content=prompt)])
    result = response.content

    if "```json" in result:
        json_str = result.split("```json")[1].split("```")[0].strip()
    else:
        json_str = result

    parsed_result = json.loads(json_str)

    code_message = CodeGenerationMessage(
        role="assistant",
        content=f"Code generation completed: ML pipeline ready",
        type="code_generation",
        generated_code=parsed_result["generated_code"],
        pipeline_code=parsed_result["pipeline_code"],
        model_code=parsed_result["model_code"]
    )

    existing_messages = state.get("messages", [])
    print(f"BEST SOLUTION: {state.get('current_best_solution')}")
    return {
        "data_file_path": state["data_file_path"],
        "data_summary": state["data_summary"],
        "user_objective": state["user_objective"],
        "iteration_count": state.get("iteration_count", 0),
        "max_iterations": 5,
        "improvement_history": state.get("improvement_history", []),
        "messages": existing_messages + [code_message],
        "data_analysis": state.get("data_analysis", {}),
        "target_analysis": state.get("target_analysis", {}),
        "feature_engineering": state.get("feature_engineering", {}),
        "solution_history": state.get("solution_history", []),
        "current_best_solution": state.get("current_best_solution"),
        "change_focus": state.get("change_focus")
    }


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