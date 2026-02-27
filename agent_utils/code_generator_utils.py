import re
from datetime import timedelta

from states.data_state import CodeGenerationMessage, MLState
from utils.extract_text import extract_hyperparameters_from_code, extract_algorithm_from_code


def create_duplicate_warning(change_focus: str, previous_code: str) -> str:
    return f"""
IMPORTANT: The previous code you generated was IDENTICAL to an earlier iteration.
The improvement strategy was: {change_focus or "initial generation"}

You MUST implement the SAME strategy ({change_focus or "initial generation"}) but with a DIFFERENT implementation.
Do NOT produce the same code again.

Previous duplicate code (DO NOT repeat this):
```python
{previous_code[:800]}
```

Think: what alternative way can you implement "{change_focus}" that is meaningfully different?
- Different hyperparameter values
- Different specific technique within the same category
- Different configuration of the same approach
"""


def create_no_change_focus_generator_prompt(user_objective: str, data_analysis: dict, target_analysis: dict,
                                            feature_engineering: dict):
    recommended = target_analysis.get("recommended_algorithms", [])
    if recommended:
        algo_lines = ["Use one of these recommended algorithms (pick the BEST fit for this problem):"]
        for i, algo in enumerate(recommended, 1):
            algo_lines.append(f"  {i}. {algo['name']}: {algo['reason']}")
            algo_lines.append(f"     Import: {algo['import']}")
            algo_lines.append(f"     Code: {algo['model_code']}")
        algorithm_section = "\n".join(algo_lines)
    else:
        algorithm_section = "No specific algorithm recommendations — choose based on problem type and data characteristics."
    target_variable = target_analysis.get("target_variable", "target")
    missing_info = data_analysis.get("missing", "")
    has_missing_data = len(str(missing_info)) > 10 and "no missing" not in str(missing_info).lower()
    missing_data_instruction = ""
    if has_missing_data:
        missing_data_instruction = f"""
        CRITICAL DATA ISSUE: The dataset contains missing values (NaNs).

        YOU MUST FOLLOW THESE RULES FOR HANDLING MISSING DATA (SMART APPROACH):

        1. TARGET VARIABLE CLEANUP:
           - Rows where target '{target_variable}' is NaN MUST be dropped immediately.

        2. FEATURE IMPUTATION STRATEGY:
           - Do NOT use SimpleImputer with 'mean' strategy blindly.
           - **For Numerical Columns**: Use `KNNImputer(n_neighbors=5)`.
             (Logic: Find 5 similar rows and impute based on them - this preserves data structure).
           - **For Categorical Columns**: Use `SimpleImputer(strategy='most_frequent')`.

        3. IMPORTS:
           - You MUST import: `from sklearn.impute import KNNImputer, SimpleImputer`
        """
    return f"""
   You are an expert Python programmer specializing in machine-learning pipelines. Your task is to create an ML pipeline.

   User objective: {user_objective}
   Target Variable: {target_analysis.get('target_variable', '')}
   Data profile: {data_analysis.get('profile', '')}
   Available columns: {data_analysis.get('columns', [])}
   *** MISSING DATA & SAFETY INSTRUCTIONS ***
   {missing_data_instruction}
   ******************************************
   FEATURE ENGINEERING REQUIREMENTS:
   - Feature Plan: {feature_engineering.get('plan', '')}
   - Preprocessing Steps: {feature_engineering.get('preprocessing_steps', [])}
   - Scaling Method: {feature_engineering.get('scaling_method', 'StandardScaler')}
   - Encoding Method: {feature_engineering.get('encoding_method', '')}
   - Features to Drop: {feature_engineering.get('features_to_drop', [])}

   ALGORITHM RECOMMENDATIONS FROM DATA ANALYSIS:
   {algorithm_section}

   MANDATORY INSTRUCTIONS:
   1. Implement the Plan: You must implement the feature engineering plan exactly as specified.
   2. Use Specified Methods: Use {feature_engineering.get('scaling_method', 'StandardScaler')} for scaling, implement all preprocessing steps {feature_engineering.get('preprocessing_steps', [])}, and drop the specified features {feature_engineering.get('features_to_drop', [])}.
   3. Generate a Complete Script: The code must be a single, runnable Python script that loads 'data.csv' and prints the final model accuracy.
   4. Extract Feature Importance: After training, extract feature importance and save to 'feature_importance.json'.
    5. CRITICAL CODING INSTRUCTION FOR DATA FLOW (FOLLOW EXACTLY):
         1. Define y: `y = data['{target_variable}']`
         2. Define X: `X = data.drop(columns=['{target_variable}'])`
         3. **DROP METADATA FIRST**: `X = X.drop(columns=['StudyID', 'Age.3.categories', ...], errors='ignore')`
         4. Identify columns FROM THE REDUCED X:
            `numerical_cols = X.select_dtypes(include=['number']).columns.tolist()`
            `categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()`

     6. MANDATORY DROP RULE:
         - EVERY drop() call MUST use errors='ignore':
         - X = X.drop(columns=[...], errors='ignore')
         - data = data.drop(columns=[...], errors='ignore')
         - NEVER write drop() without errors='ignore'. Some columns may not exist in every dataset version.

     7. CRITICAL CATEGORICAL HANDLING RULE:
         - ALWAYS check if categorical_cols is non-empty before using it:
         WRONG:
             X[categorical_cols] = SimpleImputer().fit_transform(X[categorical_cols])
         CORRECT:
             if categorical_cols:
                 X[categorical_cols] = SimpleImputer().fit_transform(X[categorical_cols])
         - This applies to EVERY operation on categorical_cols: imputing, encoding, transforming.
         - Many datasets have NO categorical columns — your code must handle this gracefully.
         - Also check dropna() — NEVER use errors='ignore' with dropna(), it does not support it:
         WRONG:
             data = data.dropna(subset=['col'], errors='ignore')
         CORRECT:
             if 'col' in data.columns:
                 data = data.dropna(subset=['col'])

     7. CRITICAL PIPELINE RULE:
         - DO NOT call `fit_transform` on X before `train_test_split`.
         - DO NOT create `X_transformed_df`.
         - ALWAYS perform `train_test_split` on the RAW DataFrame `X` (the one with original column names).
         - The ONLY place where fitting happens is `clf.fit(X_train, y_train)`, where `clf` is your Pipeline.
   MANDATORY CODE STRUCTURE:
   Your generated_code MUST include these marker sections:

   # === IMPORTS_START ===
   all import statements including json
   # === IMPORTS_END ===

   # === DATA_LOADING_START ===
   data loading and initial preparation
   # === DATA_LOADING_END ===

   # === FEATURE_ENGINEERING_START ===
   feature engineering and preprocessing steps
   # === FEATURE_ENGINEERING_END ===

   # === DATA_SPLITTING_START ===
   train-test split
   # === DATA_SPLITTING_END ===

   # === SCALING_START ===
   scaling/normalization code
   # === SCALING_END ===

    # === ALGORITHM_SELECTION_START ===
    algorithm import statement
    # === ALGORITHM_SELECTION_END ===

    # === HYPERPARAMETERS_START ===
    model = AlgorithmName(parameters)
    # === HYPERPARAMETERS_END ===

   # === MODEL_TRAINING_START ===
   model training code
   # === MODEL_TRAINING_END ===

   # === PREDICTION_START ===
   prediction and evaluation code
   # === PREDICTION_END ===

   # === FEATURE_IMPORTANCE_START ===
   import json
   feature_names = list(X_train.columns) if hasattr(X_train, 'columns') else [f'feature_{{i}}' for i in range(X_train.shape[1])]

   if hasattr(model, 'feature_importances_'):
       importance_dict = {{name: float(imp) for name, imp in zip(feature_names, model.feature_importances_)}}
   elif hasattr(model, 'coef_'):
       if len(model.coef_.shape) == 1:
           importance_dict = {{name: float(abs(coef)) for name, coef in zip(feature_names, model.coef_)}}
       else:
           importance_dict = {{name: float(abs(coef.mean())) for name, coef in zip(feature_names, model.coef_.T)}}
   else:
       importance_dict = {{}}

   with open('feature_importance.json', 'w') as f:
       json.dump(importance_dict, f)
   # === FEATURE_IMPORTANCE_END ===

   EXAMPLES:
   # === IMPORTS_START ===
   import pandas as pd
   import json
   from sklearn.ensemble import RandomForestClassifier
   from sklearn.preprocessing import StandardScaler
   # === IMPORTS_END ===

    # === ALGORITHM_SELECTION_START ===
    from sklearn.ensemble import RandomForestClassifier
    # === ALGORITHM_SELECTION_END ===

    # === HYPERPARAMETERS_START ===
    model = RandomForestClassifier(n_estimators=100, max_depth=None, random_state=42)
    # === HYPERPARAMETERS_END ===

   These markers are MANDATORY and enable precise code modifications without regenerating entire scripts.

   Return ONLY a valid JSON object in the following format:
   {{
       "generated_code": "A complete Python script that implements the feature engineering requirements with ALL marker sections INCLUDING FEATURE_IMPORTANCE section.",
       "pipeline_code": "The part of the script that defines the scikit-learn preprocessing pipeline.",
       "model_code": "The part of the script that trains the model and makes predictions."
   }}
   """


def create_algorithm_selection_prompt(current_code: str, performance_history: list, data_characteristics: dict,
                                      target_analysis: dict):
    current_algorithm = extract_algorithm_from_code(current_code)

    history_summary = []
    for entry in performance_history[-5:]:
        algo = entry.get("algorithm", "unknown")
        metrics = entry.get("metrics", {})
        history_summary.append(f"- {algo}: {metrics}")

    history_text = "\n".join(history_summary) if history_summary else "No previous attempts"

    return f"""
    You are an ML algorithm selection expert. Choose the BEST next algorithm to try.

    CURRENT ALGORITHM: {current_algorithm}

    PERFORMANCE HISTORY (last 5 attempts):
    {history_text}

    DATA CHARACTERISTICS:
    - Problem type: {data_characteristics.get('problem_type', 'classification')}
    - Number of samples: {data_characteristics.get('n_samples', 'unknown')}
    - Number of features: {data_characteristics.get('n_features', 'unknown')}
    - Class balance: {data_characteristics.get('class_balance', 'unknown')}
    - Target variable: {target_analysis.get('target_variable', 'unknown')}

    AVAILABLE ALGORITHMS FOR {data_characteristics.get('problem_type', 'classification').upper()}:

    Classification:
    - RandomForestClassifier: Good for non-linear relationships, feature importance, robust to outliers
    - GradientBoostingClassifier: Good for structured data, high accuracy, handles complex patterns
    - XGBClassifier: Faster than GradientBoosting, handles missing values, regularization built-in
    - LightGBMClassifier: Very fast, efficient for large datasets, good with categorical features
    - CatBoostClassifier: Excellent with categorical features, less tuning needed, robust
    - LogisticRegression: Good for linear problems, fast, interpretable, works well with regularization
    - SVC: Good for small to medium datasets, non-linear boundaries with RBF kernel
    - KNeighborsClassifier: Simple, no training phase, good for small datasets with clear clusters

    Regression:
    - RandomForestRegressor: Non-linear, robust to outliers, provides feature importance
    - GradientBoostingRegressor: High accuracy, handles complex patterns
    - XGBRegressor: Fast, regularization, handles missing values
    - LightGBMRegressor: Very fast, efficient memory usage
    - LinearRegression: Fast, interpretable, good baseline
    - Ridge: Linear with L2 regularization, prevents overfitting
    - Lasso: Linear with L1 regularization, feature selection
    - SVR: Non-linear regression with kernel trick

    INSTRUCTIONS:
    1. Analyze which algorithms were already tried and their performance
    2. Consider data characteristics (size, balance, features)
    3. Choose the MOST PROMISING algorithm that:
       - We haven't tried yet OR
       - Performed poorly before but with different hyperparameters could work OR
       - Is fundamentally different from what we've tried
    4. Provide clear reasoning for your choice
    5. Suggest good default hyperparameters appropriate for this dataset size and characteristics

    IMPORTANT RULES:
    - Do NOT repeat the current algorithm unless all others have been tried
    - Consider computational constraints (large datasets need fast algorithms)
    - Balance exploration (trying new algorithms) vs exploitation (refining good ones)
    - For imbalanced data, prefer algorithms that handle class weights well

    Return ONLY valid JSON:
    {{
        "algorithm": "XGBClassifier",
        "reasoning": "Detailed explanation of why this algorithm is best suited for this specific dataset and problem, considering the performance history",
        "import_statement": "from xgboost import XGBClassifier",
        "model_code": "model = XGBClassifier(n_estimators=200, learning_rate=0.1, max_depth=6, random_state=42)"
    }}
    """


def create_code_generation_message(config: dict, context_text: str) -> CodeGenerationMessage:
    return CodeGenerationMessage(
        role="assistant",
        content=context_text,
        type="code_generation",
        generated_code=config["generated_code"],
        pipeline_code=config["pipeline_code"],
        model_code=config["model_code"],
        hyperparameters=extract_hyperparameters_from_code(config['generated_code']),
    )


def create_code_generation_return_state(state: MLState, code_message: CodeGenerationMessage, response,
                                        duration) -> MLState:
    total_tokens = 0
    if response is not None:
        total_tokens = response.usage_metadata.get('total_tokens', 0)
    return {
        "data_file_path": state.get("data_file_path", ""),
        "data_summary": state.get("data_summary", ""),
        "user_objective": state.get("user_objective", ""),
        "iteration_count": state.get("iteration_count", 0),
        "max_iterations": state.get("max_iterations", 3),
        "improvement_history": state.get("improvement_history", []),
        "messages": state.get('messages', []) + [code_message],
        "data_analysis": state.get("data_analysis", {}),
        "target_analysis": state.get("target_analysis", {}),
        "optimization_config": state.get("optimization_config"),
        "feature_engineering": state.get("feature_engineering", {}),
        "solution_history": state.get("solution_history", []),
        "current_best_solution": state.get("current_best_solution"),
        "change_focus": state.get("change_focus"),
        "execution_time": state.get("execution_time", timedelta(0)) + timedelta(seconds=duration),
        "total_tokens": state.get("total_tokens", 0) + total_tokens,
        "dataset_description": state.get("dataset_description", ""),
        "feature_importance": state.get("feature_importance", {}),
        "validation_questions": state.get("validation_questions", {}),
        "research_results": state.get("research_results", []),
        "search_validation_results": state.get("search_validation_results", {})
    }


def extract_section(code, section_name):
    pattern = rf'# === {section_name}_START ===\n(.*?)\n# === {section_name}_END ==='
    match = re.search(pattern, code, re.DOTALL)
    return match.group(1).strip() if match else None


def replace_section(code, section_name, new_content):
    pattern = rf'# === {section_name}_START ===\n(.*?)\n# === {section_name}_END ==='
    replacement = f'# === {section_name}_START ===\n{new_content}\n# === {section_name}_END ==='
    return re.sub(pattern, replacement, code, flags=re.DOTALL)


def create_feature_engineering_update_prompt(current_code: str, change_focus: str, feature_engineering: dict):
    return f"""
    You are an expert Python ML Engineer. We have an existing, working Python script. 
    Your task is to MODIFY ONLY the Data Preprocessing/Feature Engineering part to implement: {change_focus}.

    CURRENT WORKING CODE:
```python
    {current_code}
```

    NEW REQUIREMENTS FOR FEATURE ENGINEERING:
    - Focus: {change_focus}
    - Plan: {feature_engineering.get('plan', '')}
    - Preprocessing Steps: {feature_engineering.get('preprocessing_steps', [])}
    - Features to drop: {feature_engineering.get('features_to_drop', [])}
    - Encoding Method: {feature_engineering.get('encoding_method', '')}
    - Scaling Method: {feature_engineering.get('scaling_method', '')}

    INSTRUCTIONS:
    1. Analyze the "CURRENT WORKING CODE".
    2. Generate a NEW 'IMPORTS' section (include everything needed + new libraries like imblearn if needed).
    3. Generate a NEW 'FEATURE_ENGINEERING' section that implements the requirements.
    4. Ensure variable names (data, X, y) are consistent with the rest of the code.
    5. DO NOT change the model, hyperparameters, or data loading.

    Return ONLY a valid JSON with exactly two fields:
    {{
        "new_imports_code": "The complete content for the # === IMPORTS === section",
        "new_feature_engineering_code": "The complete content for the # === FEATURE_ENGINEERING === section"
    }}
    """


def create_optuna_optimization_prompt(current_code: str, model_type: str):
    current_hyperparams = extract_section(current_code, "HYPERPARAMETERS") or ""

    return f"""
    You are an ML Expert. Convert the current static model definition into an Optuna Hyperparameter Optimization script.

    CURRENT CODE CONTEXT:
```python
    {current_code}
```

    CURRENT MODEL: {model_type}
    CURRENT HYPERPARAMETERS SECTION:
    {current_hyperparams}

    TASK:
    1. Generate Python code that uses 'optuna' to optimize hyperparameters for {model_type}.
    2. Define an 'objective' function that trains with cross-validation.
    3. SMART SEARCH SPACE — analyze the current hyperparameters and reason about what to search:
       - If a parameter was deliberately set to a specific value (e.g. kernel, solver, loss),
         ask yourself: was this an informed choice for this data, or just a default?
       - If the current code already reflects a conscious architectural decision (e.g. a specific
         kernel type chosen for the data structure), KEEP IT FIXED and only tune numerical params.
       - If the current code uses defaults without clear reasoning, feel free to explore alternatives.
       - Prefer loguniform over uniform for scale-sensitive params (C, learning_rate, alpha).
       - Focus search budget on parameters with highest impact for this model type.
    4. Run the study for 30 trials.
    5. Suppress optuna logs: optuna.logging.set_verbosity(optuna.logging.WARNING)
    6. CRITICAL: After optimization, retrain the 'model' variable using the best parameters on full X_train.

    REQUIRED OUTPUT FORMAT:
    Return valid JSON with two fields:
    {{
        "new_imports": "import optuna ...",
        "optuna_implementation": "The complete code block. Must end with 'model = ...' trained on full X_train."
    }}
    """