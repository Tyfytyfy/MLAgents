import json
import time

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from states.data_state import MLState, DataAnalysisMessage
from utils.data_utils import get_data_for_llm_analysis

load_dotenv()


def data_agent_node(state: MLState) -> MLState:
    time.sleep(3)
    llm = ChatOpenAI(model="gpt-4o", temperature=0)

    data_for_analysis = get_data_for_llm_analysis(state['data_summary'])

    prompt = f"""
    User objective: {state['user_objective']}

    Analyze this dataset:
    {data_for_analysis}

    Perform:
    1. Check class balance
    2. Identify NA values and outliers  
    3. Generate descriptive statistics
    4. Consider the user's goal when analyzing the dataset structure

    Return ONLY valid JSON in this exact format:
    {{
        "profile": "brief description of the dataset in context of user objective",
        "columns": ["col1", "col2", "col3"],
        "types": "description of data types",
        "missing": "missing data analysis"
    }}
    """

    response = llm.invoke([HumanMessage(content=prompt)])
    result = response.content

    print("=== DATA AGENT RAW RESPONSE ===")
    print(result)
    print("=== END DATA AGENT RESPONSE ===")

    if "```json" in result:
        json_str = result.split("```json")[1].split("```")[0].strip()
    else:
        json_str = result

    parsed_result = json.loads(json_str)

    data_message = DataAnalysisMessage(
        role="assistant",
        content=f"Data analysis completed: {json.dumps(parsed_result)}",
        type="data_analysis",
        data_profile=parsed_result["profile"],
        columns=parsed_result["columns"],
        data_types=parsed_result["types"],
        missing_data=parsed_result["missing"]
    )

    existing_messages = state.get("messages", [])

    return {
        "data_file_path": state["data_file_path"],
        "data_summary": state["data_summary"],
        "user_objective": state["user_objective"],
        "iteration_count": state.get("iteration_count", 0),
        "max_iterations": state.get("max_iterations", 3),
        "improvement_history": state.get("improvement_history", []),
        "messages": existing_messages + [data_message],
        "data_analysis": {
            "profile": parsed_result["profile"],
            "columns": parsed_result["columns"],
            "types": parsed_result["types"],
            "missing": parsed_result["missing"]
        },
        "target_analysis": state.get("target_analysis", {}),
        "feature_engineering": state.get("feature_engineering", {}),
        "solution_history": [],
        "current_best_solution": None,
        "change_focus": None
    }