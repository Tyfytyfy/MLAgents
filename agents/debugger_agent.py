import json
import time
import os
from datetime import timedelta

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

from states.data_state import MLState, CodeGenerationMessage

load_dotenv()
SOLUTIONS_DIR = "generated_solutions"


def debugger_agent_node(state: MLState) -> MLState:
    print(state.get('execution_time'))
    print(state.get('total_tokens'))

    start = time.time()
    llm = ChatOpenAI(model="gpt-4o", temperature=0)

    messages = state.get("messages", [])
    current_iteration = state.get("iteration_count", 0)

    if os.path.exists(SOLUTIONS_DIR):
        existing_files = [f for f in os.listdir(SOLUTIONS_DIR) if f.startswith(f"code_{current_iteration}_")]
        retry_count = len(existing_files)
    else:
        retry_count = 0

    print(f"=== DEBUGGER INTELLIGENCE: Retry #{retry_count} ===")

    last_code = ""
    error_details = ""
    execution_logs = ""

    for message in reversed(messages):
        msg_type = message.get("type") if isinstance(message, dict) else getattr(message, "additional_kwargs", {}).get(
            "type", "")

        if msg_type == "code_execution" and not error_details:
            if isinstance(message, dict):
                error_details = message.get("error_details", "")
                execution_logs = message.get("execution_logs", "")
            else:
                error_details = message.additional_kwargs.get("error_details", "")
                execution_logs = message.additional_kwargs.get("execution_logs", "")

        elif msg_type == "code_generation" and not last_code:
            if isinstance(message, dict):
                last_code = message.get("generated_code", "")
            else:
                last_code = message.additional_kwargs.get("generated_code", "")

        if last_code and error_details:
            break

    base_instruction = """
    You are an expert Python Machine Learning Debugger.
    The previous code execution failed. Your task is to fix the code based on the traceback.
    """

    if retry_count < 3:
        strategy_instruction = """
        STRATEGY: FIX
        1. Analyze the traceback and fix the specific error causing the crash.
        2. Make minimal changes to make the code run.
        3. Keep the logic intact if possible.
        """
    else:
        strategy_instruction = f"""
        STRATEGY: RE-ARCHITECT (CRITICAL WARNING)
        You have already failed to fix this code {retry_count} times. The error persists.

        This means your current approach to fixing it (patching lines) is WRONG. The issue is likely ARCHITECTURAL.

        Common pitfalls to check for:
        - Are you passing preprocessed data (numpy array without columns) into a pipeline that expects a DataFrame with columns?
        - Are you performing SMOTE manually and then feeding it into a Pipeline that starts with a Preprocessor? (This causes column mismatch).
        - If using SMOTE, are you using `imblearn.pipeline.Pipeline` instead of `sklearn.pipeline.Pipeline`?

        ACTION:
        - Do NOT just fix the line number.
        - REWRITE the pipeline construction logic if necessary.
        - Ensure data flow between steps (Preprocessor -> SMOTE -> Model) is compatible.
        """

    prompt = f"""
    {base_instruction}

    {strategy_instruction}

    === BROKEN CODE ===
    {last_code}

    === EXECUTION ERROR ===
    {error_details}

    === LOGS ===
    {execution_logs}

    RULES:
    1. Return ONLY the JSON with the fixed code.
    2. Ensure target is 0/1 integers.

    Return format:
    ```json
    {{
        "generated_code": "full python code string...",
        "description": "Explanation of why the previous approach failed and how you fixed the architecture."
    }}
    ```
    """

    response = llm.invoke([HumanMessage(content=prompt)])
    result = response.content

    print("=== DEBUGGER AGENT RAW RESPONSE ===")
    print(result)
    print("=== END DEBUGGER RESPONSE ===")

    if "```json" in result:
        json_str = result.split("```json")[1].split("```")[0].strip()
    else:
        json_str = result

    try:
        parsed_result = json.loads(json_str)
    except json.JSONDecodeError:
        parsed_result = {"generated_code": last_code, "description": "JSON parsing failed"}

    debugger_message = CodeGenerationMessage(
        role="assistant",
        content=f"Attempt #{retry_count}: {parsed_result.get('description', 'Fix applied')}",
        type="code_generation",
        generated_code=parsed_result["generated_code"],
        pipeline_code=parsed_result["generated_code"],
        model_code="",
        hyperparameters={}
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
        "messages": existing_messages + [debugger_message],
        "data_analysis": state.get("data_analysis", {}),
        "target_analysis": state.get("target_analysis", {}),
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