import json

from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

from states.data_state import MLState, FeatureEngineeringMessage


def feature_agent_node(state: MLState) -> MLState:
    llm = ChatOpenAI(model='gpt-4o', temperature=0)

    data_analysis = state.get("data_analysis", {})
    target_analysis = state.get("target_analysis", {})

    prompt = f"""
    User objective: {state['user_objective']}

    Plan feature engineering for this machine learning project:

    Data profile: {data_analysis.get('profile', '')}
    Available columns: {data_analysis.get('columns', [])}
    Data types: {data_analysis.get('types', '')}
    Missing data info: {data_analysis.get('missing', '')}
    Target variable: {target_analysis.get('target_variable', '')}
    Problem type: {target_analysis.get('problem_type', '')}
    Target analysis: {target_analysis.get('analysis', '')}

    Raw data sample: {state['data'][:500]}...

    Perform:
    1. Propose preprocessing for each data type (numerical, categorical) that supports user objective
    2. Decide on feature engineering (new features, transformations) relevant to the goal
    3. Choose encoding method for categorical variables appropriate for the problem
    4. Choose scaling method for numerical variables suitable for the use case
    5. Identify features to drop (low variance, high correlation, irrelevant to objective)

    Return ONLY valid JSON in this exact format:
    {{
        "feature_plan": "overall feature engineering strategy and reasoning considering user objective",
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

    return {
        "data": state["data"],
        "user_objective": state["user_objective"],
        "messages": [feature_message],
        "data_analysis": state.get("data_analysis", {}),
        "target_analysis": state.get("target_analysis", {}),
        "feature_engineering": {
            "plan": parsed_result["feature_plan"],
            "preprocessing_steps": parsed_result["preprocessing_steps"],
            "encoding_method": parsed_result["encoding_method"],
            "scaling_method": parsed_result["scaling_method"],
            "features_to_drop": parsed_result["features_to_drop"]
        },
    }

