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
You are an expert Python Machine Learning Debugger with deep understanding of data flow and sklearn pipelines.
The previous code execution failed. Your task is to identify and fix the ROOT CAUSE of the error, not just patch symptoms.
"""

    strategy_instruction = f"""
DEBUGGING STRATEGY (Retry #{retry_count}):

STEP 1: IDENTIFY THE ERROR PATTERN
Look at the error type and understand what it means:
- KeyError on column name: Column doesn't exist where you're trying to use it
- ValueError about array shapes: Data dimensions don't match
- TypeError about data types: Trying to use wrong data type (e.g., strings where floats expected)
- AttributeError: Trying to call method that doesn't exist on that object

STEP 2: TRACE THE DATA FLOW
Before making ANY changes, mentally trace through the code:

Example trace for KeyError:
```
Line 10: numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
         → numerical_cols = ['age', 'bmi', 'glucose']

Line 15: X = X.drop(columns=['glucose'])
         → X now has columns: ['age', 'bmi']
         → But numerical_cols still has: ['age', 'bmi', 'glucose']  ← MISMATCH!

Line 20: preprocessor = ColumnTransformer(transformers=[('num', ..., numerical_cols)])
         → Tries to find 'glucose' in X
         → KeyError: 'glucose'
```

STEP 3: CHECK FOR COMMON ARCHITECTURAL ISSUES

A. COLUMN TRACKING ISSUE (VERY COMMON):
   Problem: Column lists created before dropping columns

   WRONG PATTERN:
```python
   numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
   categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
   X = X.drop(columns=['col1', 'col2'])  # Dropped AFTER getting lists!
   preprocessor = ColumnTransformer(..., numerical_cols, categorical_cols)  # Uses old lists!
```

   CORRECT PATTERN:
```python
   X = X.drop(columns=['col1', 'col2'])  # Drop FIRST
   numerical_cols = X.select_dtypes(include=['number']).columns.tolist()  # Get lists AFTER
   categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
   preprocessor = ColumnTransformer(..., numerical_cols, categorical_cols)
```

B. PREPROCESSING DUPLICATION:
   Problem: Calling preprocessor.fit_transform() twice on the same data

   WRONG PATTERN:
```python
   X = preprocessor.fit_transform(X)  # Transform #1
   X_train, X_test = train_test_split(X, y)
   X_train = preprocessor.fit_transform(X_train)  # Transform #2 - ERROR!
```

   CORRECT PATTERN:
```python
   X_train, X_test = train_test_split(X, y)  # Split FIRST
   X_train = preprocessor.fit_transform(X_train)  # Transform ONCE
   X_test = preprocessor.transform(X_test)
```

C. SMOTE + SKLEARN PIPELINE:
   Problem: SMOTE doesn't work with sklearn.pipeline.Pipeline

   WRONG:
```python
   from sklearn.pipeline import Pipeline
   pipe = Pipeline([('preprocessor', ...), ('smote', SMOTE()), ('model', ...)])  # ERROR!
```

   CORRECT:
```python
   from imblearn.pipeline import Pipeline as ImbPipeline
   pipe = ImbPipeline([('preprocessor', ...), ('smote', SMOTE()), ('model', ...)])
```

D. CATEGORICAL DATA + SMOTE:
   Problem: SMOTE requires numerical data, but categorical columns not encoded

   WRONG:
```python
   X_train, X_test = train_test_split(X, y)  # X has string columns!
   X_train_res, y_train_res = SMOTE().fit_resample(X_train, y_train)  # ERROR!
```

   CORRECT:
```python
   X_train, X_test = train_test_split(X, y)
   X_train = preprocessor.fit_transform(X_train)  # Encode categorical FIRST
   X_test = preprocessor.transform(X_test)
   X_train_res, y_train_res = SMOTE().fit_resample(X_train, y_train)  # Now it works
```

E. TARGET NOT ENCODED:
   Problem: Target variable has string labels ('Yes'/'No') but metrics expect integers

   WRONG:
```python
   y = data['target']  # y has values: 'Yes', 'No'
   recall_score(y_test, y_pred)  # ERROR: pos_label=1 not in ['Yes', 'No']
```

   CORRECT:
```python
   from sklearn.preprocessing import LabelEncoder
   le = LabelEncoder()
   y = le.fit_transform(data['target'])  # y now has values: 0, 1
```

STEP 4: DETECT REPEATING ERRORS
If you see the SAME error type on DIFFERENT column names across retries, this means:
- Retry 1: KeyError: 'column_A'
- Retry 2: KeyError: 'column_B'  
- Retry 3: KeyError: 'column_C'

→ This is a PATTERN ERROR, not individual column errors!
→ The problem is ARCHITECTURAL (likely column tracking issue from Section A)
→ DON'T fix each column individually
→ FIX THE PATTERN: move column list creation AFTER dropping columns

STEP 5: MAKE THE FIX
1. Write down the root cause in plain English
2. Identify which architectural pattern (A-E) applies
3. Rewrite that section of code following the CORRECT PATTERN
4. Verify the fix addresses the root cause, not just the symptom

STEP 6: WRITE YOUR DESCRIPTION
Explain:
- What was the ROOT CAUSE (not just "it had a KeyError")
- Which architectural pattern was violated
- How your fix addresses the underlying issue
- Why this fix prevents similar errors in the future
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