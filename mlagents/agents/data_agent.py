import json
import time

import pandas as pd
from datetime import timedelta

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from mlagents.llm import get_llm

from mlagents.agent_utils.data_agent_utils import data_agent_prompt
from mlagents.state import MLState, DataAnalysisMessage
from mlagents.utils.data_utils import get_data_for_llm_analysis, data_len
from mlagents.utils.feature_relations import analyze, format_for_prompt, guess_target

load_dotenv()


def data_agent_node(state: MLState) -> MLState:
    print(state.get('execution_time'))
    print(state.get('total_tokens'))
    time.sleep(3)
    start = time.time()
    llm = get_llm("data_agent")

    data_for_analysis = get_data_for_llm_analysis(state['data_summary'])

    # Statystyki, ktore agent dostawal dotad, sa BRZEGOWE - opisuja kazda kolumne osobno.
    # Model jezykowy nie policzy z nich zaleznosci cecha-cel ani cecha-cecha, a to one
    # rozstrzygaja o wyborze algorytmu. Zmierzone na mfeat-morphological: target_agent
    # zalecil SVC/KNeighbors/GradientBoosting z heurystyki, podczas gdy najlepsza jest
    # LogisticRegression - bo nikt nie zmierzyl, ze sygnal jest tam liniowy.
    relations, meanings = {}, {}
    try:
        df_full = pd.read_csv(state["data_file_path"])
        declared = ((state.get("target_analysis") or {}).get("target_variable")
                    or state.get("target_column"))
        target = declared or guess_target(list(df_full.columns), state.get("user_objective"))
        # Znaczenia kolumn z opisu zbioru (np. steel: V5 = Pixels_Areas). Bez tego agenci
        # zgadywali nazwy z opisu i pytali o kolumny, ktorych nie ma.
        from mlagents.tools.impl.analysis_tools import _parse_meanings
        meanings = _parse_meanings(state.get("dataset_description", ""), list(df_full.columns))
        if meanings:
            data_for_analysis += ("\n\nCOLUMN MEANINGS (from the dataset description):\n" +
                                  "\n".join(f"  {k} = {v}" for k, v in meanings.items()))
            print(f"=== ZNACZENIA KOLUMN: {len(meanings)} z {df_full.shape[1]} rozpoznanych z opisu ===")
        relations = analyze(df_full, target, guessed=declared is None)
        data_for_analysis += format_for_prompt(relations)
        gain = (relations.get("linear_signal") or {}).get("nonlinear_gain")
        if gain is not None:
            print(f"=== RELACJE CECH: zysk z nieliniowosci {gain:+.4f}, "
                  f"cech bez informacji {len(relations.get('zero_information', []))} ===")
    except Exception as exc:
        print(f"ANALIZA RELACJI pominieta: {type(exc).__name__}: {exc}")

    prompt = data_agent_prompt(state.get('user_objective'), data_for_analysis)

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
        missing_data=parsed_result["missing"],
        outliers_info=parsed_result["outliers"],
        data_length=data_len(state['data_summary'])
    )

    existing_messages = state.get("messages", [])
    end = time.time()
    return {
        "data_file_path": state["data_file_path"],
        "data_summary": state["data_summary"],
        "user_objective": state["user_objective"],
        "iteration_count": state.get("iteration_count", 0),
        "max_iterations": state.get("max_iterations", 3),
        "max_debug_attempts": state.get("max_debug_attempts", 3),
        "debug_count": state.get("debug_count", 0),
        "dataset_name": state.get("dataset_name", ""),
        "improvement_history": state.get("improvement_history", []),
        "messages": existing_messages + [data_message],
        "data_analysis": {
            "profile": parsed_result["profile"],
            "columns": parsed_result["columns"],
            "types": parsed_result["types"],
            "missing": parsed_result["missing"],
            "outliers": parsed_result["outliers"],
            # Interpretacja zmierzonych relacji. Bez tych dwoch pol wnioski gina tutaj,
            # a target_agent - ktory czyta wlasnie data_analysis - wraca do heurystyk.
            "signal": parsed_result.get("signal", ""),
            "linearity": parsed_result.get("linearity", ""),
            "data_length": data_len(state['data_summary'])
        },
        "feature_relations": relations,
        "column_meanings": meanings,
        "target_analysis": state.get("target_analysis", {}),
        "optimization_config": state.get("optimization_config"),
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