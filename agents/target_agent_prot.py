import json

from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

from states.data_state import DataState


def target_agent_node(state: DataState) -> DataState:
    llm = ChatOpenAI(model='gpt-4o', temperature=0.0)

    prompt = f"""
    Analyze this data for target variable selection:
    
    Data profile: {state['data_profile']}
    Available columns: {state['columns']}
    Data types: {state['data_types']}
    Missing data info: {state['missing_data']}
    
    Raw data sample: {state['data'][:500]}...

    Perform:
    1. Analyze each column as potential target variable
    2. Check correlations and relationships between variables
    3. Determine if this is classification or regression problem
    4. Recommend the most likely target variable with reasoning

    Return ONLY valid JSON in this exact format:
    {{
        "target_variable": "recommended_column_name",
        "problem_type": "classification or regression",
        "target_analysis": "detailed reasoning for target selection and problem type"
    }}
    """

    response = llm.invoke([HumanMessage(content=prompt)])
    result = response.content

    print("=== TARGET AGENT RAW RESPONSE ===")
    print(result)
    print("=== END TARGET RESPONSE ===")

    if "```json" in result:
        json_str = result.split("```json")[1].split("```")[0].strip()
    else:
        json_str = result

    parsed_result = json.loads(json_str)

    target_variable = parsed_result["target_variable"]
    problem_type = parsed_result["problem_type"]
    target_analysis = parsed_result["target_analysis"]

    return {
        "data": state["data"],
        "data_profile": state["data_profile"],
        "columns": state["columns"],
        "data_types": state["data_types"],
        "missing_data": state["missing_data"],
        "target_variable": target_variable,
        "problem_type": problem_type,
        "target_analysis": target_analysis,
        "feature_plan": state.get("feature_plan", ""),
        "preprocessing_steps": state.get("preprocessing_steps", []),
        "encoding_method": state.get("encoding_method", ""),
        "scaling_method": state.get("scaling_method", ""),
        "features_to_drop": state.get("features_to_drop", []),
    }