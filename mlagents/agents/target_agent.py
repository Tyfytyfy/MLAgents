import json
import time
from datetime import timedelta

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

from mlagents.agent_utils.target_agent_utils import target_agent_prompt
from mlagents.state import MLState, TargetAnalysisMessage
from mlagents.utils.data_utils import get_data_for_llm_analysis

load_dotenv()

def target_agent_node(state: MLState) -> MLState:
    print(state.get('execution_time'))
    print(state.get('total_tokens'))
    time.sleep(3)
    start = time.time()
    llm = ChatOpenAI(model="gpt-4o", temperature=0)

    data_analysis = state.get("data_analysis", {})
    data_for_analysis = get_data_for_llm_analysis(state['data_summary'])

    prompt = target_agent_prompt(state.get("user_objective"), data_analysis, data_for_analysis)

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
    optimization_config = {
        "primary_metric": parsed_result.get("primary_metric", "accuracy"),
        "metric_direction": parsed_result.get("metric_direction", "maximize"),
        "target_value": parsed_result.get("target_value"),  # może być None
        "stop_condition": ">=" if parsed_result.get("metric_direction", "maximize") == "maximize" else "<=",
        "metric_reasoning": parsed_result.get("metric_reasoning", ""),
        "secondary_metrics": parsed_result.get("secondary_metrics", [])
    }

    print(f"OPTIMIZATION CONFIG")
    print(f"Primary: {optimization_config['primary_metric']} ({optimization_config['metric_direction']})")
    print(f"Target: {optimization_config['target_value']}")
    print(
        f"Secondary: {', '.join(optimization_config['secondary_metrics']) if optimization_config['secondary_metrics'] else 'none'}")
    print(f"Reasoning: {optimization_config['metric_reasoning']}")
    recommended = parsed_result.get("recommended_algorithms", [])
    if recommended:
        print(f"Recommended algorithms: {[a['name'] for a in recommended]}")

    target_message = TargetAnalysisMessage(
        role="assistant",
        content=f"Target analysis completed: {json.dumps(parsed_result)}",
        type="target_analysis",
        target_variable=parsed_result["target_variable"],
        problem_type=parsed_result["problem_type"],
        target_analysis=parsed_result["target_analysis"]
    )

    existing_messages = state.get("messages", [])
    end = time.time()
    return {
        "data_file_path": state["data_file_path"],
        "data_summary": state["data_summary"],
        "user_objective": state["user_objective"],
        "iteration_count": state.get("iteration_count", 0),
        "max_iterations": state.get("max_iterations", 3),
        "improvement_history": state.get("improvement_history", []),
        "messages": existing_messages + [target_message],
        "data_analysis": state.get("data_analysis", {}),
        "target_analysis": {
            "target_variable": parsed_result["target_variable"],
            "problem_type": parsed_result["problem_type"],
            "analysis": parsed_result["target_analysis"],
            "recommended_algorithms": parsed_result.get("recommended_algorithms", [])
        },
        "optimization_config": optimization_config,
        "feature_engineering": state.get("feature_engineering", {}),
        "solution_history": state.get("solution_history", []),
        "current_best_solution": state.get("current_best_solution"),
        "change_focus": state.get("change_focus"),
        "execution_time": state.get("execution_time", timedelta(0)) + timedelta(seconds=end - start),
        "total_tokens": state.get("total_tokens", 0) + response.usage_metadata.get('total_tokens', 0),
        "dataset_description": state.get("dataset_description", ""),
        "feature_importance": state.get("feature_importance", {}),
        "validation_questions": state.get("validation_questions", {}),
        "research_results": state.get("research_results", []),
        "search_validation_results": state.get("search_validation_results", {})
    }