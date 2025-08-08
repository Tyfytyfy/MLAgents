import json

from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

from states.data_state import DataState


def feature_agent_node(state: DataState) -> DataState:
    llm = ChatOpenAI(model='gpt-4o', temperature=0)

    prompt = f"""
        Plan feature engineering for this machine learning project:

        Data profile: {state['data_profile']}
        Available columns: {state['columns']}
        Data types: {state['data_types']}
        Missing data info: {state['missing_data']}
        Target variable: {state['target_variable']}
        Problem type: {state['problem_type']}
        Target analysis: {state['target_analysis']}

        Raw data sample: {state['data'][:500]}...

        Perform:
        1. Propose preprocessing for each data type (numerical, categorical)
        2. Decide on feature engineering (new features, transformations)
        3. Choose encoding method for categorical variables
        4. Choose scaling method for numerical variables  
        5. Identify features to drop (low variance, high correlation, irrelevant)

        Return ONLY valid JSON in this exact format:
        {{
            "feature_plan": "overall feature engineering strategy and reasoning",
            "preprocessing_steps": ["step1", "step2", "step3"],
            "encoding_method": "specific encoding method (e.g. one-hot, label, target)",
            "scaling_method": "specific scaling method (e.g. standard, minmax, robust)",
            "features_to_drop": ["feature1", "feature2"]
        }}
    """

    response = llm.invoke([HumanMessage(content=prompt)])
    result = response.content

    print("=== FEATURE AGENT RAW RESPONSE ===")
    print(result)
    print("=== END FEATURE AGENT RESPONSE ===")

    if "```json" in result:
        json_str = result.split("```json")[1].split("```")[0].strip()
    else:
        json_str = result

    parsed_result = json.loads(json_str)

    feature_plan = parsed_result["feature_plan"]
    preprocessing_steps = parsed_result["preprocessing_steps"]
    encoding_method = parsed_result["encoding_method"]
    scaling_method = parsed_result["scaling_method"]
    features_to_drop = parsed_result["features_to_drop"]

    return {
        "data": state["data"],
        "data_profile": state["data_profile"],
        "columns": state["columns"],
        "data_types": state["data_types"],
        "missing_data": state["missing_data"],
        "target_variable": state["target_variable"],
        "problem_type": state["problem_type"],
        "target_analysis": state["target_analysis"],
        "feature_plan": feature_plan,
        "preprocessing_steps": preprocessing_steps,
        "encoding_method": encoding_method,
        "scaling_method": scaling_method,
        "features_to_drop": features_to_drop,
    }

