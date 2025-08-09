import json
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from states.data_state import MLState, CodeGenerationMessage


def code_generator_agent_node(state: MLState) -> MLState:
    llm = ChatOpenAI(model="gpt-4o", temperature=0)

    data_analysis = state.get("data_analysis", {})
    target_analysis = state.get("target_analysis", {})
    feature_engineering = state.get("feature_engineering", {})

    prompt = f"""
    User objective: {state['user_objective']}

    Generate complete ML pipeline code based on the analysis:

    Data Analysis:
    - Profile: {data_analysis.get('profile', '')}
    - Columns: {data_analysis.get('columns', [])}
    - Data types: {data_analysis.get('types', '')}
    - Missing data: {data_analysis.get('missing', '')}

    Target Analysis:
    - Target variable: {target_analysis.get('target_variable', '')}
    - Problem type: {target_analysis.get('problem_type', '')}
    - Analysis: {target_analysis.get('analysis', '')}

    Feature Engineering:
    - Plan: {feature_engineering.get('plan', '')}
    - Preprocessing steps: {feature_engineering.get('preprocessing_steps', [])}
    - Encoding method: {feature_engineering.get('encoding_method', '')}
    - Scaling method: {feature_engineering.get('scaling_method', '')}
    - Features to drop: {feature_engineering.get('features_to_drop', [])}

    Generate complete, working Python code that:
    1. Loads the data from 'data.csv' file
    2. Implements the preprocessing steps (encoding, scaling, feature dropping)
    3. Splits data into train/test
    4. Creates and trains appropriate ML model for the problem type
    5. Evaluates the model with proper metrics
    6. Uses sklearn, pandas, numpy libraries
    7. Includes all necessary imports
    8. Is ready to run without modifications
    9. Prints metrics in format 'metric_name: value' for easy parsing
    10. IMPORTANT: Always use exactly 'data.csv' as the filename in pd.read_csv()
    
    Return ONLY valid JSON in this exact format:
    {{
        "generated_code": "complete working Python script with all imports and functions",
        "pipeline_code": "specific preprocessing pipeline code section",
        "model_code": "specific model training and evaluation code section"
    }}
    """

    response = llm.invoke([HumanMessage(content=prompt)])
    result = response.content

    print("=== CODE GENERATOR AGENT RAW RESPONSE ===")
    print(result)
    print("=== END CODE GENERATOR RESPONSE ===")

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

    return {
        "data": state["data"],
        "user_objective": state["user_objective"],
        "messages": [code_message],
        "data_analysis": state.get("data_analysis", {}),
        "target_analysis": state.get("target_analysis", {}),
        "feature_engineering": state.get("feature_engineering", {}),
    }