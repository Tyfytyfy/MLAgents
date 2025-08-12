import json
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from states.data_state import MLState, CodeGenerationMessage


def code_generator_agent_node(state: MLState) -> MLState:
    llm = ChatOpenAI(model="gpt-4o", temperature=0)

    data_analysis = state.get("data_analysis", {})
    target_analysis = state.get("target_analysis", {})
    feature_engineering = state.get("feature_engineering", {})

    improvement_context = get_improvement_context(state)
    current_iteration = state.get("iteration_count", 0)

    if current_iteration > 0 and improvement_context:
        prompt = f"""
You are an expert Python programmer specializing in machine-learning pipelines. Your task is to fix a failed ML pipeline.

---
CRITICAL CONTEXT FROM PREVIOUS FAILED RUN - ITERATION {current_iteration}:
{improvement_context}
---

A new feature engineering plan has been created based on the failure analysis. Your goal is to generate a new, corrected Python script that successfully implements this plan.

DATA TO USE:
- COLUMNS: {data_analysis.get('columns')}

NEW FEATURE ENGINEERING PLAN TO IMPLEMENT:
- Plan: {feature_engineering.get('plan', '')}
- Preprocessing Steps: {feature_engineering.get('preprocessing_steps', [])}
- Scaling Method: {feature_engineering.get('scaling_method', '')}
- Encoding Method: {feature_engineering.get('encoding_method', '')}
- Features to Drop: {feature_engineering.get('features_to_drop', [])}

MANDATORY INSTRUCTIONS FOR FIXING THE CODE:
1.  Analyze and Implement: Carefully read the "ANALYSIS OF PREVIOUS FAILURE" and "RECOMMENDATIONS FROM THE IMPROVEMENT AGENT". You must implement the **new feature engineering plan**, which is a direct response to these issues.
2.  Logical Order: This is the most critical instruction. When building a scikit-learn Pipeline, the order of operations matters.
    -   You MUST ensure that any step requiring specific columns (e.g., creating interaction terms from 'alcohol' and 'sulphates') is placed BEFORE any step that might remove or transform those columns (e.g., PCA or selecting a subset of columns).
    -   Failing to do this will result in a KeyError or similar error. Think step-by-step about how the DataFrame/NumPy array changes at each stage of the pipeline.
3.  Complete Script: The code must be a single, runnable Python script that loads 'data.csv', trains a model, and prints the final accuracy.
4.  Use Specified Methods: You must use the exact methods specified in the NEW FEATURE ENGINEERING PLAN, such as {feature_engineering.get('scaling_method', 'StandardScaler')} for scaling.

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
1.  Implement the Plan: You must implement the feature engineering plan exactly as specified.
2.  Use Specified Methods: Use {feature_engineering.get('scaling_method', 'StandardScaler')} for scaling, implement all preprocessing steps {feature_engineering.get('preprocessing_steps', [])}, and drop the specified features {feature_engineering.get('features_to_drop', [])}.
3.  Generate a Complete Script: The code must be a single, runnable Python script that loads 'data.csv' and prints the final model accuracy.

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
    }


def get_improvement_context(state: MLState) -> str:
    messages = state.get("messages", [])
    current_iteration = state.get("iteration_count", 0)

    if current_iteration == 0:
        return ""

    context_parts = []

    validation_message = next((m for m in reversed(messages) if m.additional_kwargs.get("type") == "validation"), None)
    if validation_message:
        assessment = validation_message.additional_kwargs.get("model_assessment", "No detailed error description.")
        context_parts.append(f"ANALYSIS OF PREVIOUS FAILURE CAUSE:\n{assessment}\n")

    improvement_message = next((m for m in reversed(messages) if m.additional_kwargs.get("type") == "improvement"),
                               None)
    if improvement_message:
        actions = improvement_message.additional_kwargs.get("recommended_actions", [])
        if actions:
            context_parts.append("RECOMMENDATIONS FROM THE IMPROVEMENT AGENT BASED ON THE FAILURE:")
            for i, action in enumerate(actions, 1):
                context_parts.append(f"{i}. {action}")

    execution_message = next((m for m in reversed(messages) if m.additional_kwargs.get("type") == "code_execution"),
                             None)
    if execution_message and execution_message.additional_kwargs.get("error_log"):
        error_log = execution_message.additional_kwargs.get("error_log")
        context_parts.append(f"\nDETAILED ERROR LOG FROM PREVIOUS ITERATION:\n{error_log}\n")

    if not context_parts:
        return ""

    context_parts.append(
        "\nCRITICAL: The new feature engineering plan from the 'feature_agent' was formulated based on the ABOVE recommendations and error analysis. Your task is to strictly implement it to fix the identified issue.")

    return "\n".join(context_parts)