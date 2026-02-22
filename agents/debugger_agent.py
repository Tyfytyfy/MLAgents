import json
import time
from datetime import timedelta

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

from states.data_state import MLState, CodeGenerationMessage

load_dotenv()


def extract_message_data(msg):
    if hasattr(msg, 'additional_kwargs'):
        return msg.additional_kwargs
    elif isinstance(msg, dict):
        return msg
    return None


def get_debug_history(state: MLState, limit=3):
    history = []
    messages = state.get("messages", [])
    current_iteration = state.get("iteration_count", 0)

    for msg in reversed(messages):
        msg_data = extract_message_data(msg)

        if msg_data and msg_data.get("type") == "code_execution" and msg_data.get("execution_status") == "error":
            msg_iteration = msg_data.get("iteration", current_iteration)
            if msg_iteration == current_iteration:
                history.append({
                    "error": msg_data.get("error_details", "")[:500],
                    "logs": msg_data.get("execution_logs", "")[:200]
                })

        if len(history) >= limit:
            break

    return history


def count_debug_retries(state: MLState):
    messages = state.get("messages", [])
    current_iteration = state.get("iteration_count", 0)
    retry_count = 0

    for msg in reversed(messages):
        msg_data = extract_message_data(msg)
        if not msg_data:
            continue

        if msg_data.get("type") == "code_execution":
            msg_iteration = msg_data.get("iteration", current_iteration)
            if msg_iteration == current_iteration and msg_data.get("execution_status") == "error":
                retry_count += 1
            elif msg_iteration != current_iteration:
                break

    return retry_count


def get_strategy_instruction(retry_count: int):
    if retry_count <= 1:
        return """
DEBUGGING STRATEGY:

STEP 1: IDENTIFY THE ERROR PATTERN
Look at the error type:
- KeyError on column name: Column doesn't exist where you're trying to use it
- ValueError about array shapes: Data dimensions don't match
- TypeError about data types: Trying to use wrong data type
- AttributeError: Trying to call method that doesn't exist

STEP 2: CHECK FOR COMMON ARCHITECTURAL ISSUES

A. COLUMN TRACKING ISSUE (VERY COMMON):
   Problem: Column lists created before dropping columns

   WRONG:
   numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
   X = X.drop(columns=['col1', 'col2'])
   preprocessor = ColumnTransformer(..., numerical_cols)

   CORRECT:
   X = X.drop(columns=['col1', 'col2'])
   numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
   preprocessor = ColumnTransformer(..., numerical_cols)

B. PREPROCESSING DUPLICATION:
   WRONG: X = preprocessor.fit_transform(X) then X_train = preprocessor.fit_transform(X_train)
   CORRECT: Split first, then fit_transform on X_train only

C. SMOTE + SKLEARN PIPELINE:
   WRONG: sklearn.pipeline.Pipeline with SMOTE
   CORRECT: imblearn.pipeline.Pipeline

D. CATEGORICAL DATA + SMOTE:
   WRONG: SMOTE on data with strings
   CORRECT: Encode first, then SMOTE

E. TARGET NOT ENCODED:
   WRONG: y with string labels
   CORRECT: LabelEncoder for y first

STEP 3: MAKE THE FIX
1. Identify which architectural pattern applies
2. Rewrite following the CORRECT PATTERN
3. Ensure target variable is encoded if categorical
"""
    else:
        return """
SIMPLIFIED STRATEGY:

Previous attempts failed. Focus on:
1. Column tracking: Drop columns BEFORE creating column lists
2. If using SMOTE: Use imblearn.pipeline.Pipeline and encode data first
3. Target encoding: Use LabelEncoder if target is categorical
4. Consider SIMPLIFYING the approach if errors persist
"""


def debugger_agent_node(state: MLState) -> MLState:
    print(state.get('execution_time'))
    print(state.get('total_tokens'))

    start = time.time()
    llm = ChatOpenAI(model="gpt-4o", temperature=0)

    messages = state.get("messages", [])
    retry_count = count_debug_retries(state)
    current_debug_count = state.get("debug_count", 0) + 1

    print(f"=== DEBUGGER INTELLIGENCE: Retry #{retry_count} | Total debug attempts this iteration: {current_debug_count} ===")

    last_code = ""
    error_details = ""
    execution_logs = ""

    for message in reversed(messages):
        msg_data = extract_message_data(message)
        if not msg_data:
            continue

        msg_type = msg_data.get("type", "")

        if msg_type == "code_execution" and not error_details:
            error_details = msg_data.get("error_details", "")
            execution_logs = msg_data.get("execution_logs", "")

        elif msg_type == "code_generation" and not last_code:
            last_code = msg_data.get("generated_code", "")

        if last_code and error_details:
            break

    debug_history = get_debug_history(state, limit=3)

    history_text = ""
    if debug_history:
        history_text = "\n=== PREVIOUS FAILED DEBUG ATTEMPTS ===\n"
        for i, attempt in enumerate(debug_history, 1):
            history_text += f"\nAttempt {i}:\n"
            history_text += f"Error: {attempt['error']}\n"
            if attempt['logs']:
                history_text += f"Logs: {attempt['logs']}\n"

        history_text += "\nCRITICAL: All above attempts FAILED. You MUST try a COMPLETELY DIFFERENT approach.\n"
        history_text += "DO NOT repeat the same type of fix. Analyze WHY previous attempts failed.\n"
        history_text += "If you see the SAME error pattern repeating, it's an ARCHITECTURAL issue, not a specific column issue.\n"
        history_text += "===========================================\n\n"

    base_instruction = """
You are an expert Python Machine Learning Debugger with deep understanding of data flow and sklearn pipelines.
The previous code execution failed. Your task is to identify and fix the ROOT CAUSE of the error, not just patch symptoms.
"""

    strategy_instruction = get_strategy_instruction(retry_count)

    prompt = f"""
{base_instruction}

{history_text}

{strategy_instruction}

=== BROKEN CODE ===
{last_code}

=== EXECUTION ERROR ===
{error_details}

=== LOGS ===
{execution_logs}

INSTRUCTIONS:
1. Follow the debugging strategy step-by-step
2. Identify the ROOT CAUSE, not just the symptom
3. Apply the appropriate architectural fix
4. Ensure target variable is encoded to 0/1 integers if it's categorical
5. Return ONLY valid JSON with the fixed code

Return format:
```json
{{
    "generated_code": "full python code string...",
    "description": "ROOT CAUSE: [explain the architectural issue]. FIX: [explain how you fixed it and why this prevents future errors]."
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
        print("=== JSON PARSING FAILED - RETRYING WITH SIMPLER PROMPT ===")

        simple_prompt = f"""
        Fix this code. Return ONLY valid JSON with "generated_code" and "description" fields.

        Broken code:
        {last_code[:1000]}

        Error:
        {error_details[:500]}
        """

        retry_response = llm.invoke([HumanMessage(content=simple_prompt)])
        retry_result = retry_response.content

        if "```json" in retry_result:
            json_str = retry_result.split("```json")[1].split("```")[0].strip()
        else:
            json_str = retry_result

        try:
            parsed_result = json.loads(json_str)
        except json.JSONDecodeError:
            parsed_result = {
                "generated_code": last_code,
                "description": "JSON parsing failed twice - using original code"
            }

    if not parsed_result.get("generated_code"):
        parsed_result["generated_code"] = last_code
        parsed_result["description"] = "No code generated - using original"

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
        "max_debug_attempts": state.get("max_debug_attempts", 3),
        "debug_count": current_debug_count,
        "improvement_history": state.get("improvement_history", []),
        "messages": existing_messages + [debugger_message],
        "data_analysis": state.get("data_analysis", {}),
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