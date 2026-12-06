import json
import time
from datetime import timedelta

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from mlagents.llm import get_llm

from mlagents.state import MLState, CodeGenerationMessage

load_dotenv()


def extract_message_data(msg):
    if hasattr(msg, 'additional_kwargs'):
        return msg.additional_kwargs
    elif isinstance(msg, dict):
        return msg
    return None


def get_debug_history(state: MLState, limit=3):
    """
    Returns list of (full_code, error) pairs from previous failed attempts
    in the current iteration, newest first.
    """
    history = []
    messages = state.get("messages", [])
    current_iteration = state.get("iteration_count", 0)

    pending_error = None
    pending_logs = None

    for msg in reversed(messages):
        msg_data = extract_message_data(msg)
        if not msg_data:
            continue

        msg_type = msg_data.get("type", "")

        # Step 1: find a failed execution
        if msg_type == "code_execution" and msg_data.get("execution_status") == "error":
            msg_iteration = msg_data.get("iteration", current_iteration)
            if msg_iteration != current_iteration:
                break
            pending_error = msg_data.get("error_details", "")
            pending_logs = msg_data.get("execution_logs", "")

        # Step 2: find the code that caused it
        elif msg_type == "code_generation" and pending_error is not None:
            history.append({
                "code": msg_data.get("generated_code", ""),
                "error": pending_error,
                "logs": pending_logs or "",
            })
            pending_error = None
            pending_logs = None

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


def get_error_fingerprint(error_text: str) -> str:
    """Classify error into category to detect repeating patterns."""
    e = error_text.lower()
    if "selectkbest" in e and "nan" in e:
        return "NAN_SELECTKBEST"
    if "input x contains nan" in e:
        return "NAN_IN_X"
    if "not in index" in e or ("keyerror" in e and "column" in e):
        return "COLUMN_NOT_FOUND"
    if "is not defined" in e:
        return "UNDEFINED_VARIABLE"
    if "smote" in e or ("imblearn" in e and "error" in e):
        return "SMOTE_ERROR"
    if "shape" in e and ("mismatch" in e or "dimension" in e):
        return "SHAPE_MISMATCH"
    if ("string" in e or "str" in e) and ("classifier" in e or "fit" in e):
        return "TARGET_NOT_ENCODED"
    return "GENERIC"


def count_same_error_retries(state: MLState, current_fingerprint: str) -> int:
    """Count consecutive retries with the SAME error fingerprint."""
    messages = state.get("messages", [])
    current_iteration = state.get("iteration_count", 0)
    same_count = 0
    for msg in reversed(messages):
        msg_data = extract_message_data(msg)
        if not msg_data:
            continue
        if msg_data.get("type") == "code_execution":
            msg_iteration = msg_data.get("iteration", current_iteration)
            if msg_iteration != current_iteration:
                break
            if msg_data.get("execution_status") == "error":
                fp = get_error_fingerprint(msg_data.get("error_details", ""))
                if fp == current_fingerprint:
                    same_count += 1
                else:
                    break
    return same_count


def get_strategy_instruction(retry_count: int, error_fingerprint: str = "GENERIC", same_error_count: int = 0) -> str:
    if same_error_count >= 3:
        specific = {
            "NAN_SELECTKBEST": """
THE PROBLEM: SelectKBest receives NaN values. This happens because ColumnTransformer
with separate transformers for numerical/categorical columns outputs a numpy array
where some columns are still NaN (passthrough columns, or imputer not covering all cols).

MANDATORY FIX - do this exactly:
1. REMOVE SelectKBest entirely from the code.
2. REMOVE ColumnTransformer entirely.
3. Instead, process columns sequentially:
   a. numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
   b. categorical_cols = X.select_dtypes(include=['object','category']).columns.tolist()
   c. For numerical: X[numerical_cols] = SimpleImputer(strategy='median').fit_transform(X[numerical_cols])
   d. For categorical: X[categorical_cols] = SimpleImputer(strategy='most_frequent').fit_transform(X[categorical_cols])
   e. For categorical: use pd.get_dummies(X, columns=categorical_cols) OR LabelEncoder per column
   f. assert X.isnull().sum().sum() == 0  # verify no NaN before continuing
4. Do train_test_split on the clean X
5. Apply scaler only to numerical columns after split
""",
            "NAN_IN_X": """
THE PROBLEM: NaN values exist in X when passed to sklearn estimator.

MANDATORY FIX:
1. After defining X and before train_test_split, add:
   for col in X.columns:
       if X[col].dtype in ['float64', 'int64']:
           X[col] = X[col].fillna(X[col].median())
       else:
           X[col] = X[col].fillna(X[col].mode()[0] if len(X[col].mode()) > 0 else 'missing')
2. Add assertion: assert X.isnull().sum().sum() == 0, f"NaN still present: {X.isnull().sum()}"
3. Only then proceed with any sklearn transformers.
""",
            "COLUMN_NOT_FOUND": """
THE PROBLEM: Column referenced by name doesn't exist in X at that point in the code.
Usually caused by: defining column list BEFORE dropping columns, or encoding changing column names.

MANDATORY FIX:
1. Define y and drop target FIRST.
2. Drop any metadata/unwanted columns.
3. ONLY THEN define numerical_cols and categorical_cols from the reduced X.
4. Never reference hardcoded column names after encoding (names change with get_dummies).
5. After any transformation that returns numpy array, stop using column names entirely.
""",
            "UNDEFINED_VARIABLE": """
THE PROBLEM: Variable used before it was defined (e.g. skf, best_params used outside scope).

MANDATORY FIX:
1. Check where the variable is defined vs where it's used.
2. If skf is undefined: add skf = StratifiedKFold(n_splits=10) before it's used.
3. If best_params is undefined: it was defined inside a function/loop and not returned.
   Either return it, or define model directly with parameters instead of best_params dict.
4. Make all variables flat at module level, avoid defining them inside conditionals.
""",
        }
        instruction = specific.get(error_fingerprint, f"""
THE PROBLEM: Error '{error_fingerprint}' has occurred {same_error_count} times with the same root cause.

MANDATORY: Completely rewrite the FEATURE_ENGINEERING section from scratch using only:
- fillna() directly on DataFrame columns (no ColumnTransformer)
- LabelEncoder per categorical column (no OneHotEncoder pipelines)  
- Explicit imputation before any sklearn call
- assert X.isnull().sum().sum() == 0 after imputation
- Simple sequential steps, no nested pipelines
""")
        return f"""
CRITICAL: THE SAME ERROR ({error_fingerprint}) HAS OCCURRED {same_error_count} TIMES IN A ROW.
Your previous fixes are not working. The architecture is broken, not just a small detail.

{instruction}

DO NOT repeat any approach from previous attempts. The fix above is mandatory.
"""

    if retry_count <= 1:
        return """
DEBUGGING STRATEGY:

STEP 1: IDENTIFY THE ERROR PATTERN
- NaN in X before SelectKBest/estimator: missing imputation step
- KeyError / not in index: column list defined before dropping columns
- undefined variable: variable defined in wrong scope
- SMOTE error: using wrong Pipeline import

STEP 2: COMMON ARCHITECTURAL FIXES

A. NaN BEFORE SKLEARN TRANSFORMER (most common with ColumnTransformer):
   ColumnTransformer with remainder='passthrough' does NOT impute passthrough columns.
   WRONG: ColumnTransformer then SelectKBest directly
   CORRECT: impute ALL columns first, THEN ColumnTransformer, THEN SelectKBest
   OR: skip SelectKBest entirely

B. COLUMN TRACKING:
   WRONG: identify cols → drop cols → use old list in transformer
   CORRECT: drop cols FIRST → then identify cols from reduced X

C. SMOTE: use imblearn.pipeline.Pipeline, not sklearn.pipeline.Pipeline

D. TARGET ENCODING: LabelEncoder if y.dtype == object

STEP 3: APPLY THE FIX
"""
    else:
        return f"""
PREVIOUS {retry_count} ATTEMPTS FAILED. Error type: {error_fingerprint} (same {same_error_count}x).

REQUIRED SIMPLIFICATION:
1. If NaN error: impute ALL columns with fillna() directly on X before any sklearn transformer.
   Add: assert X.isnull().sum().sum() == 0 after imputation to verify.
2. If using ColumnTransformer producing NaN: remove it, use sequential imputation instead.
3. If SelectKBest fails: remove it or ensure zero NaN before it.
4. Simplify until the error is gone, then add complexity back if needed.
"""


def debugger_agent_node(state: MLState) -> MLState:
    print(state.get('execution_time'))
    print(state.get('total_tokens'))

    start = time.time()
    llm = get_llm("debugger_agent")

    messages = state.get("messages", [])
    retry_count = count_debug_retries(state)

    print(f"=== DEBUGGER INTELLIGENCE: Retry #{retry_count} ===")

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

    error_fingerprint = get_error_fingerprint(error_details)
    same_error_count = count_same_error_retries(state, error_fingerprint)
    print(f"=== ERROR FINGERPRINT: {error_fingerprint} (same {same_error_count}x in a row) ===")

    debug_history = get_debug_history(state, limit=3)

    history_text = ""
    if debug_history:
        history_text = f"\n=== PREVIOUS FAILED ATTEMPTS (newest first) ===\n"
        history_text += f"Same error type '{error_fingerprint}' repeated {same_error_count}x.\n"
        for i, attempt in enumerate(debug_history, 1):
            history_text += f"\n--- Attempt #{i} CODE ---\n"
            history_text += attempt["code"]
            history_text += f"\n--- Attempt #{i} ERROR ---\n"
            history_text += attempt["error"]
            if attempt["logs"]:
                history_text += f"\n--- Attempt #{i} LOGS ---\n"
                history_text += attempt["logs"][:300]
            history_text += "\n"
        history_text += "\nCRITICAL: All above attempts FAILED.\n"
        history_text += "Study the code carefully — do NOT repeat the same architectural pattern.\n"
        history_text += "===========================================\n\n"

    base_instruction = """
You are an expert Python Machine Learning Debugger with deep understanding of data flow and sklearn pipelines.
The previous code execution failed. Your task is to identify and fix the ROOT CAUSE of the error, not just patch symptoms.
"""

    strategy_instruction = get_strategy_instruction(retry_count, error_fingerprint, same_error_count)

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
        hyperparameters={},
        source="debugger",      # ramie ENF: naprawy debuggera nie sa wymuszane (par_automation/protokol_v2.md §6.1)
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
        "search_validation_results": state.get("search_validation_results", {}),
        "dataset_name": state.get("dataset_name", ""),
        "debug_count": state.get("debug_count", 0) + 1,
        "max_debug_attempts": state.get("max_debug_attempts", 3),
    }