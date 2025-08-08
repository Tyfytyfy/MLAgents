import json
from typing import TypedDict, List

from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.constants import END
from langgraph.graph import StateGraph

from states.data_state import DataState


def data_agent_node(state: DataState) -> DataState:
    llm = ChatOpenAI(model="gpt-4o", temperature=0)

    prompt = f"""
    Analyze this data: {state['data']}

    Perform:
    1. Check class balance
    2. Identify NA values and outliers  
    3. Generate descriptive statistics

    Return ONLY valid JSON in this exact format:
    {{
        "profile": "brief description of the dataset",
        "columns": ["col1", "col2", "col3"],
        "types": "description of data types",
        "missing": "missing data analysis"
    }}
    """

    response = llm.invoke([HumanMessage(content=prompt)])
    result = response.content

    print("=== RAW LLM RESPONSE ===")
    print(result)
    print("=== END RESPONSE ===")

    if "```json" in result:
        json_str = result.split("```json")[1].split("```")[0].strip()
    else:
        json_str = result

    parsed_result = json.loads(json_str)

    profile = parsed_result["profile"]
    columns = parsed_result["columns"]
    types = parsed_result["types"]
    missing = parsed_result["missing"]

    return {
        "data": state["data"],
        "data_profile": profile,
        "columns": columns,
        "data_types": types,
        "missing_data": missing,
        "target_variable": state.get("target_variable", ""),
        "problem_type": state.get("problem_type", ""),
        "target_analysis": state.get("target_analysis", ""),
        "feature_plan": state.get("feature_plan", ""),
        "preprocessing_steps": state.get("preprocessing_steps", []),
        "encoding_method": state.get("encoding_method", ""),
        "scaling_method": state.get("scaling_method", ""),
        "features_to_drop": state.get("features_to_drop", []),
    }


