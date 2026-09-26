import json
import re
import time
from datetime import timedelta

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from mlagents.llm import get_llm

from mlagents.agent_utils.target_agent_utils import target_agent_prompt
from mlagents.utils.metric_utils import canonical_metric_name
from mlagents.state import MLState, TargetAnalysisMessage
from mlagents.utils.data_utils import get_data_for_llm_analysis
from mlagents.meta.reachability import check_target

load_dotenv()

def build_measurements_block(state) -> str:
    lines = []
    meta = state.get("dataset_meta") or {}
    if meta.get("landmark_stump") is not None:
        lines.append(f"  landmarkers: decision stump {meta['landmark_stump']:.3f}, "
                     f"naive Bayes {meta.get('landmark_nb', float('nan')):.3f}")
    if meta.get("imbalance_ratio") is not None:
        lines.append(f"  class imbalance ratio (minority/majority): {meta['imbalance_ratio']:.2f}")
    rel = (state.get("feature_relations") or {}).get("linear_signal") or {}
    if rel.get("nonlinear_gain") is not None:
        lines.append(f"  non-linearity gain: {rel['nonlinear_gain']:+.4f} accuracy "
                     f"(linear {rel['linear']:.4f} vs flexible {rel['nonlinear']:.4f})")
    fr = state.get("feature_relations") or {}
    if fr.get("n_features"):
        lines.append(f"  features: {fr['n_features']}, zero-information: "
                     f"{len(fr.get('zero_information', []))}, redundant pairs: "
                     f"{len(fr.get('redundant_pairs', []))}")
    if not lines:
        return ""
    return "       MEASURED ON THIS DATASET:\n" + "\n".join("     " + l for l in lines) + "\n"


def target_agent_node(state: MLState) -> MLState:
    print(state.get('execution_time'))
    print(state.get('total_tokens'))
    time.sleep(3)
    start = time.time()
    llm = get_llm("target_agent")

    data_analysis = state.get("data_analysis", {})
    data_for_analysis = get_data_for_llm_analysis(state['data_summary'])

    # Piec heurystyk ('HIGH DIMENSIONAL -> RandomForest') zastapione trzema zmierzonymi
    # liczbami dla TEGO zbioru. Zmierzone na mfeat-morphological: heurystyka zalecila
    # SVC/KNN/GradientBoosting, podczas gdy LogisticRegression byla najlepsza o 2,5 pp -
    # bo nikt nie zmierzyl, ze sygnal jest tam liniowy.
    measurements = build_measurements_block(state)
    prompt = target_agent_prompt(state.get("user_objective"), data_analysis, data_for_analysis,
                                 measurements=measurements)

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
    # Prog zatrzymania z celu uzytkownika, gdy model go nie poda. Zmierzone: qwen3.5:4b na
    # vehicle zwrocil target_value=null i protokol zatrzymania nie dzialal mimo wyniku 0,8393
    # przy progu 83%. Parsowanie jest deterministyczne, wiec nie zalezy od modelu.
    if parsed_result.get("target_value") is None:
        m = re.search(r"(\d{1,3}(?:[.,]\d+)?)\s*%|(0\.\d+)\s*(?:accuracy|acc\b)",
                      state.get("user_objective", "") or "", re.I)
        if m:
            raw = m.group(1) or m.group(2)
            val = float(str(raw).replace(",", "."))
            parsed_result["target_value"] = val / 100.0 if val > 1 else val
            print(f"PROG z celu uzytkownika (model nie podal): {parsed_result['target_value']}")
    # Osiagalnosc celu: zalozenie 2 twierdzenia o zbieznosci postuluje, ze cel da sie
    # osiagnac. Sprawdzamy to wobec oszacowania sufitu z przesiewu i RAPORTUJEMY; przyciecie
    # wlacza --cap-target, bo ciche obnizanie celu uzytkownika byloby zla domyslna decyzja.
    _cel, _kom = check_target(parsed_result.get("target_value"), state.get("dataset_name"),
                              cap=bool(state.get("cap_target")))
    if _kom:
        print(_kom)
    parsed_result["target_value"] = _cel
    optimization_config = {
        "primary_metric": canonical_metric_name(parsed_result.get("primary_metric", "accuracy")),
        "metric_direction": parsed_result.get("metric_direction", "maximize"),
        "target_value": parsed_result.get("target_value"),  # może być None
        "stop_condition": ">=" if parsed_result.get("metric_direction", "maximize") == "maximize" else "<=",
        "metric_reasoning": parsed_result.get("metric_reasoning", ""),
        "secondary_metrics": parsed_result.get("secondary_metrics", [])
    }

    print(f"OPTIMIZATION CONFIG")
    print(f"Primary: {optimization_config['primary_metric']} ({optimization_config['metric_direction']})")
    # Kolumna celu znana z konfiguracji rozstrzyga. Zmierzone: qwen3.5:4b na steel wskazal
    # 'Other_Faults' zamiast 'target' i cala sonda oraz 30 iteracji padly na KeyError.
    known = state.get("target_column")
    if known and known != parsed_result.get("target_variable"):
        print(f"UWAGA: LLM wskazal target '{parsed_result.get('target_variable')}', "
              f"konfiguracja mowi '{known}' - biore konfiguracje")
        parsed_result["target_variable"] = known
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