import re
from datetime import timedelta

from mlagents.codegen.evaluation_template import hide_test
from mlagents.state import CodeGenerationMessage, MLState
from mlagents.utils.extract_text import extract_hyperparameters_from_code, extract_algorithm_from_code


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


def without_plan(prompt: str) -> str:
    """Wariant „bez planu” (kontrola WorldCIST): znika sekcja planu cech i polecenie jego realizacji.

    Sam pusty plan nie wystarcza, bo szablon wstawia wtedy domyślny StandardScaler.
    """
    prompt = re.sub(r"[ ]*FEATURE ENGINEERING REQUIREMENTS:\n.*?(?=[ ]*ALGORITHM RECOMMENDATIONS)", "", prompt,
                    flags=re.DOTALL)
    return re.sub(r"[ ]*1\. Implement the Plan:.*?(?=[ ]*3\. Generate a Complete Script)", "", prompt, flags=re.DOTALL)


def create_no_change_focus_generator_prompt(user_objective: str, data_analysis: dict, target_analysis: dict,
                                            feature_engineering: dict):
    if feature_engineering.get("omit_plan"):
        rest = {k: v for k, v in feature_engineering.items() if k != "omit_plan"}
        return without_plan(create_no_change_focus_generator_prompt(user_objective, data_analysis, target_analysis, rest))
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
   4a. REPRODUCIBILITY REQUIREMENT: At the top of every script (right after imports), you MUST set random seeds:
       ```
       import random
       import numpy as np
       RANDOM_SEED = 42
       random.seed(RANDOM_SEED)
       np.random.seed(RANDOM_SEED)
       ```
       Every model, train_test_split, and cross-validation call MUST use random_state=42.
    5. CROSS-VALIDATION REQUIREMENT: Use stratified 10-fold cross-validation (StratifiedKFold with n_splits=10, shuffle=True, random_state=42) for model evaluation. Use cross_val_score or cross_val_predict from sklearn. Report metrics from cross-validation, not just a single train-test split.

     6. CRITICAL CODING INSTRUCTION FOR DATA FLOW (FOLLOW EXACTLY):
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
         - NEVER drop, sample, subsample, duplicate or resample ROWS of X / y, and NEVER drop, merge
           or binarize CLASSES of y. The evaluation must cover the whole task: the framework checks
           the number of rows and the class counts and rejects the code ("ZMIANA ZADANIA").
           Missing values: impute them inside the Pipeline (SimpleImputer etc.), do not dropna().
           Class imbalance: resample only INSIDE the Pipeline (imblearn.pipeline.Pipeline).
           Too slow: use a cheaper estimator or estimator-level subsampling (e.g. subsample=,
           max_samples=), never shrink the data.

     7. CRITICAL PIPELINE RULE:
         - DO NOT call `fit_transform` on X before `train_test_split`.
         - DO NOT create `X_transformed_df`.
         - ALWAYS perform `train_test_split` on the RAW DataFrame `X` (the one with original column names).
         - The ONLY place where fitting happens is `clf.fit(X_train, y_train)`, where `clf` is your Pipeline.

     7b. CRITICAL — NO RESAMPLING OUTSIDE THE VALIDATION FOLD:
         - NEVER call `.fit_resample(X, y)` on the full dataset. This is DATA LEAKAGE:
           SMOTE interpolates new points from neighbours, so a synthetic point can land in
           the test fold while the points it was built from stay in the training fold.
           Measured impact: accuracy 0.9242 instead of 0.7970 — a 12.7 pp fake gain.
         - Any resampler (SMOTE, ADASYN, RandomOverSampler, RandomUnderSampler) MUST be a STEP
           inside an imblearn Pipeline, so it is refitted separately in every fold:

               from imblearn.pipeline import Pipeline as ImbPipeline
               from imblearn.over_sampling import SMOTE
               clf = ImbPipeline(steps=[
                   ('preprocessor', preprocessor),
                   ('sampler', SMOTE(random_state=42)),   # applied ONLY to the training part of each fold
                   ('classifier', model),
               ])

         - Alternative without any resampler: `class_weight='balanced'` in the estimator.
         - The line `X, y = SMOTE(...).fit_resample(X, y)` placed before the split is FORBIDDEN
           and the generated code will be rejected before execution.

     7c. THE EVALUATION PROTOCOL IS NOT YOURS TO WRITE:
         - The framework injects a fixed protocol: stratified 10-fold cross-validation over
           the full `X`, with `model` cloned and refitted from scratch inside every fold.
           It also prints all per-fold and mean metrics. You must NOT write any of it.
         - Therefore `model` MUST be an UNFITTED estimator or Pipeline that carries ALL
           preprocessing - scaling, resampling, feature selection - as its steps:

               model = ImbPipeline(steps=[
                   ('scaler', StandardScaler()),
                   ('sampler', SMOTE(random_state=42)),
                   ('classifier', SVC(probability=True)),
               ])

         - Do NOT call train_test_split, do NOT call model.fit(...), do NOT print metrics.
           Names like X_train / X_test do not exist; referencing them fails the static check.
         - If you tune hyperparameters, assign the resulting TUNED-BUT-UNFITTED estimator to
           `model` (e.g. `model = ImbPipeline(...)` built from `study.best_params`), and run
           the tuning itself only on data you construct yourself inside HYPERPARAMETERS.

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
   # FRAMEWORK-MANAGED - write exactly this one line and nothing else:
   pass
   # === DATA_SPLITTING_END ===

   # === SCALING_START ===
   # Scaling must be a STEP of the pipeline assigned to `model`, never a standalone
   # fit_transform on X. Put the comment here and the step in ALGORITHM_SELECTION.
   # === SCALING_END ===

    # === ALGORITHM_SELECTION_START ===
    algorithm import statement
    # === ALGORITHM_SELECTION_END ===

    # === HYPERPARAMETERS_START ===
    model = AlgorithmName(parameters)
    # === HYPERPARAMETERS_END ===

   # === MODEL_TRAINING_START ===
   # FRAMEWORK-MANAGED - write exactly this one line and nothing else:
   pass
   # === MODEL_TRAINING_END ===

   # === PREDICTION_START ===
   # FRAMEWORK-MANAGED - write exactly this one line and nothing else:
   pass
   # === PREDICTION_END ===

   # === FEATURE_IMPORTANCE_START ===
   import json
   feature_names = list(X.columns) if hasattr(X, 'columns') else [f'feature_{{i}}' for i in range(X.shape[1])]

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
   import random
   import pandas as pd
   import numpy as np
   import json
   from sklearn.ensemble import RandomForestClassifier
   from sklearn.preprocessing import StandardScaler
   RANDOM_SEED = 42
   random.seed(RANDOM_SEED)
   np.random.seed(RANDOM_SEED)
   # === IMPORTS_END ===

    # === ALGORITHM_SELECTION_START ===
    from sklearn.ensemble import RandomForestClassifier
    # === ALGORITHM_SELECTION_END ===

    # === HYPERPARAMETERS_START ===
    model = RandomForestClassifier(n_estimators=100, max_depth=None, random_state=42)
    # === HYPERPARAMETERS_END ===

   # === PREDICTION_START ===
   from sklearn.model_selection import StratifiedKFold
   from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
   import numpy as np

   skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
   fold_metrics = []

   for fold_num, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
       X_train_fold, X_test_fold = X.iloc[train_idx], X.iloc[test_idx]
       y_train_fold, y_test_fold = y.iloc[train_idx], y.iloc[test_idx]

       clf.fit(X_train_fold, y_train_fold)
       y_pred_fold = clf.predict(X_test_fold)
       y_proba_fold = clf.predict_proba(X_test_fold)

       acc = accuracy_score(y_test_fold, y_pred_fold)
       prec = precision_score(y_test_fold, y_pred_fold, average='weighted', zero_division=0)
       rec = recall_score(y_test_fold, y_pred_fold, average='weighted', zero_division=0)
       f1_val = f1_score(y_test_fold, y_pred_fold, average='weighted', zero_division=0)
       try:
           if y_proba_fold.shape[1] == 2:
               auc = roc_auc_score(y_test_fold, y_proba_fold[:, 1])
           else:
               auc = roc_auc_score(y_test_fold, y_proba_fold, multi_class='ovr', average='weighted')
       except Exception:
           auc = 0.0

       fold_metrics.append({{'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1_val, 'roc_auc': auc}})
       print(f"Fold {{fold_num}} Accuracy: {{acc}}")
       print(f"Fold {{fold_num}} Precision: {{prec}}")
       print(f"Fold {{fold_num}} Recall: {{rec}}")
       print(f"Fold {{fold_num}} F1 Score: {{f1_val}}")
       print(f"Fold {{fold_num}} ROC AUC: {{auc}}")

   print(f"Accuracy: {{np.mean([m['accuracy'] for m in fold_metrics])}}")
   print(f"Precision: {{np.mean([m['precision'] for m in fold_metrics])}}")
   print(f"Recall: {{np.mean([m['recall'] for m in fold_metrics])}}")
   print(f"F1 Score: {{np.mean([m['f1'] for m in fold_metrics])}}")
   print(f"ROC AUC: {{np.mean([m['roc_auc'] for m in fold_metrics])}}")
   # === PREDICTION_END ===

   These markers are MANDATORY and enable precise code modifications without regenerating entire scripts.

   Return ONLY a valid JSON object with a SINGLE field:
   {{
       "generated_code": "A complete Python script that implements the feature engineering requirements with ALL marker sections INCLUDING FEATURE_IMPORTANCE section."
   }}
   Do not repeat parts of the script in extra fields - the framework extracts the sections from
   the markers itself. Repeating them wasted a third of the output budget and truncated the
   answer mid-string, which made the whole iteration unusable.
   """


def annotate_with_measurements(catalog_text: str, portfolio_results: list | None) -> str:
    """Dopisuje zmierzone accuracy przy nazwach modeli w statycznym katalogu.

    Katalog opisuje modele ogolnikami ("Good for non-linear relationships"), ktore sa
    priorem, nie pomiarem. Postawione obok zmierzonych wynikow tworza sprzecznosc —
    a zmierzone na mfeat-morphological, wygrywa prior: target_agent zalecil SVC,
    sonda zmierzyla LogisticRegression jako lepsza, wygenerowano SVC 34x i LogReg 0 razy.
    """
    if not portfolio_results:
        return catalog_text
    measured = {r["model"]: r for r in portfolio_results}
    out = []
    for line in catalog_text.split("\n"):
        for name, r in measured.items():
            if line.strip().startswith(f"- {name}:"):
                line = (f"    - {name}: MEASURED ON THIS DATASET accuracy {r['accuracy']:.4f} "
                        f"(+/- {r['std']:.4f}) with {r['scaler']}")
                break
        out.append(line)
    ranked = sorted(measured.values(), key=lambda r: -r["accuracy"])
    note = ("\n    Lines marked MEASURED are results on THIS dataset, not general properties.\n"
            f"    Best measured: {ranked[0]['model']} ({ranked[0]['accuracy']:.4f}). "
            "Prefer a measured option unless you have a concrete reason to expect better;\n"
            "    unmeasured algorithms are candidates, not recommendations.\n")
    return "\n".join(out) + note


def create_algorithm_selection_prompt(current_code: str, performance_history: list, data_characteristics: dict,
                                      target_analysis: dict, portfolio_results: list | None = None):
    current_algorithm = extract_algorithm_from_code(current_code)

    history_summary = []
    for entry in performance_history[-5:]:
        algo = entry.get("algorithm", "unknown")
        metrics = hide_test(entry.get("metrics", {}))
        history_summary.append(f"- {algo}: {metrics}")

    history_text = "\n".join(history_summary) if history_summary else "No previous attempts"

    algorithms_catalog = annotate_with_measurements(f"""AVAILABLE ALGORITHMS FOR {data_characteristics.get('problem_type', 'classification').upper()}:

    Classification:
    - RandomForestClassifier: Good for non-linear relationships, feature importance, robust to outliers
    - GradientBoostingClassifier: Good for structured data, high accuracy, handles complex patterns
    - XGBClassifier: Faster than GradientBoosting, handles missing values, regularization built-in
    - LightGBMClassifier: Very fast, efficient for large datasets, good with categorical features
    - CatBoostClassifier: Excellent with categorical features, less tuning needed, robust
    - LogisticRegression: Good for linear problems, fast, interpretable, works well with regularization
    - SVC: Good for small to medium datasets, non-linear boundaries with RBF kernel
    - KNeighborsClassifier: Simple, no training phase, good for small datasets with clear clusters""",
        portfolio_results)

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

    {algorithms_catalog}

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
    - ALWAYS include random_state=42 in the model_code for reproducibility

    Return ONLY valid JSON. The values are PLACEHOLDERS - do not copy them; choose the
    algorithm AND its parameters for this dataset, citing the performance history and
    the measured results above:
    {{
        "algorithm": "<class name>",
        "reasoning": "<why this algorithm for THIS dataset, referring to measured numbers>",
        "import_statement": "<import statement>",
        "model_code": "model = <ClassName>(<parameters chosen for this dataset>, random_state=42)"
    }}
    """


def create_code_generation_message(config: dict, context_text: str) -> CodeGenerationMessage:
    """Toleruje niekompletna odpowiedz modelu.

    Zmierzone: gdy LLM zwrocil JSON bez pola `generated_code` (obcieta albo niepoprawna
    odpowiedz), indeksowanie wprost rzucalo KeyError i przerywalo CALY przebieg. Zdarzalo sie
    to w ok. 1 na 10 przebiegow generatora promptowego. Teraz brakujacy kod daje pusta
    generacje, ktora odsiew oznaczy jako blad iteracji - debugger dostaje szanse, a przebieg
    idzie dalej."""
    code = config.get("generated_code") or ""
    if not code:
        print("!!! GENERATOR: odpowiedz bez pola 'generated_code' — iteracja bedzie oznaczona "
              f"jako nieudana (klucze w odpowiedzi: {sorted(config)[:6]})")
    # Sekcje wyciagamy z markerow, gdy model ich nie powtorzyl w osobnych polach — prompt
    # prosi juz tylko o jedno pole, zeby nie marnowac budzetu wyjscia na duplikat kodu.
    pipeline_code = config.get("pipeline_code") or (extract_section(code, "FEATURE_ENGINEERING") or "")
    model_code = config.get("model_code") or (extract_section(code, "HYPERPARAMETERS") or "")
    return CodeGenerationMessage(
        role="assistant",
        content=context_text,
        type="code_generation",
        generated_code=code,
        pipeline_code=pipeline_code,
        model_code=model_code,
        hyperparameters=extract_hyperparameters_from_code(code) if code else {},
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
    # funkcja zamiast napisu: re.sub interpretuje w napisie '\\n', '\\d', '\\1', a kod
    # z modelu czesto je zawiera (np. sep='\\t', wzorce regex) - byl psuty albo rzucal re.error
    return re.sub(pattern, lambda _m: replacement, code, flags=re.DOTALL)


def _strategy_hints(change_focus: str) -> list[str]:
    from mlagents.control.strategy_contract import HINTS
    return HINTS.get(change_focus or "", [])


def create_decision_rule_prompt(current_code: str, metrics: dict) -> str:
    """Wrapper decyzyjny wokol pipeline'u. Zmierzone: AUC daleko ponad accuracy i recall jednej
    klasy ~0.35 to problem ciecia prawdopodobienstw, nie modelu - zadna klasa sklearn tego nie
    robi, wiec generator pisze wlasna."""
    per_class = (metrics or {}).get("per_class", {})
    return f"""
    You are an expert Python ML Engineer. We have an existing, working Python script whose model
    ranks well but assigns labels badly (see metrics). Your task is to add a DECISION RULE: a wrapper
    class around the whole pipeline that turns predict_proba into labels better than plain argmax.

    CURRENT WORKING CODE:
```python
    {current_code}
```

    MEASURED: roc_auc={metrics.get('roc_auc')}, accuracy={metrics.get('accuracy')},
    per-class recall={per_class.get('recall')}, support={per_class.get('support')}

    REQUIREMENTS:
    1. Define a class in the ALGORITHM_SELECTION section: `class Wrapper(ClassifierMixin, BaseEstimator)`
       IN THIS ORDER (with BaseEstimator first, scikit-learn 1.6 does not treat it as a classifier
       and the evaluation fails); __init__(self, estimator=None, ...) must store every argument under the same
       name; fit(X, y) must tune the rule on OUT-OF-FOLD predictions of the training data
       (sklearn.model_selection.cross_val_predict with method="predict_proba", 3 folds) and then fit
       a clone of the estimator on all of X; predict_proba and predict must use the tuned rule
       (e.g. per-class multiplicative weights, or thresholds). No row may score itself.
    2. In the HYPERPARAMETERS section set `model = YourWrapper(estimator=<the existing unfitted pipeline>)`.
       Keep the existing pipeline exactly as it is inside the wrapper.
    3. Do NOT touch any other section. Do not fit anything at module level.

    Return ONLY a valid JSON with exactly two fields:
    {{
        "new_algorithm_selection_code": "imports + the wrapper class definition",
        "new_hyperparameters_code": "the existing pipeline definition + model = Wrapper(estimator=...)"
    }}
    """


def create_ensemble_prompt(current_code: str, performance_history: list) -> str:
    """Zespol z roznych rodzin wokol obecnego lidera. Zmierzone na steel: soft voting
    HistGB + ExtraTrees dal najlepsza selekcje dnia (0,8192)."""
    hist = "\n".join(f"    - {h.get('algorithm')}: {(h.get('metrics') or {}).get('accuracy')}"
                     for h in (performance_history or [])[-8:]) or "    (none)"
    return f"""
    You are an expert Python ML Engineer. We have an existing, working Python script. Your task is
    to replace the single classifier with an ENSEMBLE of different model families that includes
    the current one.

    CURRENT WORKING CODE:
```python
    {current_code}
```

    MODELS MEASURED SO FAR THIS RUN (accuracy, 10-fold):
{hist}

    REQUIREMENTS:
    1. In ALGORITHM_SELECTION: imports for the members. In HYPERPARAMETERS: the members and
       `model = ...` as an UNFITTED Pipeline whose last step is a soft-voting VotingClassifier or a
       StackingClassifier (cv=3, LogisticRegression meta-learner) over 2-3 members from DIFFERENT
       families (e.g. gradient boosting + extra trees + SVC/logistic). Keep the current best member.
       Keep any preprocessing steps already in the pipeline.
    2. Members must be deterministic (random_state=42) and reasonably fast (n_jobs=-1 where supported).
    3. Do NOT touch any other section. Do not fit anything at module level.

    Return ONLY a valid JSON with exactly two fields:
    {{
        "new_algorithm_selection_code": "imports for all members and the ensemble class",
        "new_hyperparameters_code": "member definitions + model = Pipeline(... VotingClassifier/StackingClassifier ...)"
    }}
    """


# Akcje, ktore ucza sie z danych (wybor cech, skalowanie, przeprobkowanie), musza byc
# krokiem Pipeline'u: szablon dopasowuje `model` osobno w kazdym foldzie. Zrobione w sekcji
# FEATURE_ENGINEERING dzialaja na calym zbiorze - pilotaz qwen (vehicle, 1.11.2026):
# SelectKBest(...).fit_transform(X, y) przed podzialem, czyli przeciek etykiet.
PIPELINE_STEP_FOCUS = {"feature_selection", "scaling_method", "class_balancing"}


def _data_action_instructions(change_focus: str) -> str:
    if change_focus in PIPELINE_STEP_FOCUS:
        return """
    INSTRUCTIONS:
    1. This change LEARNS FROM DATA, so it must be a STEP of the Pipeline assigned to `model`
       (the framework refits `model` from scratch inside each of 10 validation folds).
       Do NOT fit, transform or select anything at module level on X / y.
       - feature_selection: a step such as ('select', SelectKBest(mutual_info_classif, k=...)),
         ('select', SelectFromModel(ExtraTreesClassifier(random_state=42))), RFE, or
         VarianceThreshold, placed BEFORE the classifier step.
       - scaling_method: exactly ONE scaler step replacing the existing one.
       - class_balancing: an imblearn sampler step (then the Pipeline must be imblearn.pipeline.Pipeline)
         or class_weight on the classifier.
    2. Rewrite the HYPERPARAMETERS section: the SAME classifier with the SAME hyperparameters and
       the SAME other steps, plus the requested step. Keep `model = Pipeline(...)` unfitted.
    3. Return the complete new IMPORTS section (everything needed). Keep FEATURE_ENGINEERING as is
       unless a row-wise change is truly required.

    Return ONLY a valid JSON:
    {
        "new_imports_code": "The complete content for the # === IMPORTS === section",
        "new_hyperparameters_code": "The complete content for the # === HYPERPARAMETERS === section"
    }"""
    return """
    INSTRUCTIONS:
    1. Analyze the "CURRENT WORKING CODE".
    2. Generate a NEW 'IMPORTS' section (include everything needed + new libraries like imblearn if needed).
    3. Generate a NEW 'FEATURE_ENGINEERING' section that implements the requirements. Every operation
       there must be ROW-WISE: a new column computed only from other columns of the same row
       (X['a'] / X['b'], X[cols].mean(axis=1)), or a FIXED constant threshold from domain knowledge.
       FORBIDDEN in this section: column statistics over all rows (.mean(), .median(), .std(),
       .var(), .quantile(), .nlargest(), .rank(), pd.qcut) and anything fitted on y - they see the
       test fold and are rejected before execution. Anything learned from the data belongs in the
       Pipeline assigned to `model`.
    4. Ensure variable names (data, X, y) are consistent with the rest of the code.
    5. DO NOT change the model, hyperparameters, or data loading.

    Return ONLY a valid JSON with exactly two fields:
    {
        "new_imports_code": "The complete content for the # === IMPORTS === section",
        "new_feature_engineering_code": "The complete content for the # === FEATURE_ENGINEERING === section"
    }"""


def data_context_for_prompt(csv_path: str | None, target: str | None, description: str = "",
                            max_columns: int = 60) -> str:
    """Kontekst danych dla akcji cech: opis zbioru i DOKLADNE kolumny ze statystykami.

    Zaleta modelu jezykowego to znajomosc dziedziny, ale prompt akcji danych nie zawieral
    ani opisu zbioru, ani listy kolumn. Pilotaz qwen (vehicle, 1.11.2026): cechy pochodne
    odwolywaly sie do zgadywanych 'Radius', 'Area', 'length', a prawdziwe kolumny to
    COMPACTNESS, RADIUS_RATIO, ELONGATEDNESS... - kod byl pusty albo generyczny.
    Na churn, gdzie nazwy byly w kodzie lidera, model zbudowal cechy dziedzinowe i poprawil wynik.
    """
    if not csv_path:
        return ""
    try:
        import pandas as pd
        df = pd.read_csv(csv_path)
    except Exception:
        return ""
    if not target or target not in df.columns:
        target = df.columns[-1]
    linie = []
    opis = re.sub(r"\s+", " ", description or "").strip()
    if opis:
        linie.append(f"DATASET DESCRIPTION: {opis[:1200]}")
    klasy = df[target].value_counts()
    linie.append(f"TARGET: '{target}', classes: " +
                 ", ".join(f"{k} ({v})" for k, v in klasy.head(12).items()))
    linie.append(f"COLUMNS ({df.shape[1] - 1} features, {len(df)} rows) - use EXACTLY these names:")
    cechy = [c for c in df.columns if c != target]
    for c in cechy[:max_columns]:
        k = df[c]
        if pd.api.types.is_numeric_dtype(k):
            linie.append(f"  - {c}: numeric, min {k.min():.4g}, median {k.median():.4g}, "
                         f"max {k.max():.4g}, missing {int(k.isna().sum())}")
        else:
            top = ", ".join(map(str, k.value_counts().head(4).index))
            linie.append(f"  - {c}: categorical, {k.nunique()} levels (e.g. {top}), "
                         f"missing {int(k.isna().sum())}")
    if len(cechy) > max_columns:
        linie.append(f"  ... and {len(cechy) - max_columns} more columns of the same kind")
    return "\n".join(linie)


def create_feature_engineering_update_prompt(current_code: str, change_focus: str, feature_engineering: dict,
                                             data_context: str = ""):
    derived_rule = ("""
    DERIVED FEATURES MUST USE DOMAIN KNOWLEDGE: read the dataset description and column names
    above, think what the columns physically or economically mean, and build features a domain
    expert would build (meaningful ratios, sums, differences, interactions, thresholds known to
    matter). Use ONLY column names listed above - never guess names. One comment line per feature
    explaining why it should help. Do not create blind all-pairs ratios.
""" if change_focus == "derived_features" else "")
    return f"""
    You are an expert Python ML Engineer. We have an existing, working Python script. 
    Your task is to MODIFY ONLY the Data Preprocessing/Feature Engineering part to implement: {change_focus}.

    DATA CONTEXT:
{data_context or "    (not available)"}
{derived_rule}

    CURRENT WORKING CODE:
```python
    {current_code}
```

    NEW REQUIREMENTS FOR FEATURE ENGINEERING:
    - Focus: {change_focus}
    - What this focus means: {"; ".join(_strategy_hints(change_focus)) or "see plan"}
    - Plan: {feature_engineering.get('plan', '')}
    - Preprocessing Steps: {feature_engineering.get('preprocessing_steps', [])}
    - Features to drop: {feature_engineering.get('features_to_drop', [])}
    - Encoding Method: {feature_engineering.get('encoding_method', '')}
    - Scaling Method: {feature_engineering.get('scaling_method', '')}

{_data_action_instructions(change_focus)}
    """


def create_optuna_optimization_prompt(current_code: str, model_type: str):
    current_hyperparams = extract_section(current_code, "HYPERPARAMETERS") or ""
    feature_engineering_section = extract_section(current_code, "FEATURE_ENGINEERING") or ""
    splitting_section = extract_section(current_code, "DATA_SPLITTING") or ""

    # Extract variable names actually used in the code so LLM knows the contract
    import re
    import re
    pipeline_var = "clf"

    def _zmienna_istnieje(nazwa: str) -> bool:
        """Czy w kodzie jest PRZYPISANIE do tej zmiennej.

        Wcześniej sprawdzano samą obecność napisu, a "scaler" występuje w pipeline'ach
        jako nazwa kroku — ('scaler', StandardScaler()) — mimo że zmiennej nie ma.
        Prompt informował wtedy LLM, że zmienna istnieje, i generowany kod Optuny
        wywalał się na NameError.
        """
        return re.search(rf"^\s*{nazwa}\s*=(?!=)", current_code or "", re.M) is not None

    preprocessor_var = "preprocessor" if _zmienna_istnieje("preprocessor") else None
    scaler_var = "scaler" if _zmienna_istnieje("scaler") else None

    # Build pipeline construction string based on what variables exist
    if preprocessor_var and scaler_var:
        pipeline_str = f"Pipeline(steps=[('preprocessor', {preprocessor_var}), ('scaler', {scaler_var}), ('classifier', model)])"
    elif preprocessor_var:
        pipeline_str = f"Pipeline(steps=[('preprocessor', {preprocessor_var}), ('classifier', model)])"
    else:
        pipeline_str = "Pipeline(steps=[('classifier', model)])"

    return f"""
You are an ML Expert. Your ONLY task is to replace the HYPERPARAMETERS section with Optuna optimization.

THE EXISTING CODE (DO NOT CHANGE ANYTHING OUTSIDE HYPERPARAMETERS SECTION):
```python
{current_code}
```

VARIABLES ALREADY DEFINED BEFORE HYPERPARAMETERS SECTION:
- X_train, X_test, y_train, y_test  (from DATA_SPLITTING)
- preprocessor (ColumnTransformer)  {"— exists" if preprocessor_var else "— does NOT exist"}
- scaler                             {"— exists" if scaler_var else "— does NOT exist"}

CURRENT HYPERPARAMETERS SECTION (replace this):
{current_hyperparams}

CURRENT MODEL: {model_type}

YOUR TASK — write the new HYPERPARAMETERS section:
1. Define optuna objective function that uses cross_val_score on X_train only
2. Inside objective, build pipeline as: {pipeline_str}
3. Run study for 30 trials, suppress logs: optuna.logging.set_verbosity(optuna.logging.WARNING)
4. After study: set `model = {model_type}(**best_params)` — just define model, do NOT call fit()
5. Set `{pipeline_var} = {pipeline_str}` — just define clf, do NOT call fit()

CRITICAL CONTRACT — the section AFTER yours (MODEL_TRAINING) will call:
    {pipeline_var}.fit(X_train, y_train)
So your section must NOT call fit() — only define `model` and `{pipeline_var}`.

SEARCH SPACE for {model_type}:
- SVC: C=loguniform(1e-2, 1e3), gamma=loguniform(1e-4, 1e1), keep kernel='rbf'
- RandomForestClassifier/Regressor: n_estimators=int(50,500), max_depth=int(3,20), min_samples_split=int(2,10)
- GradientBoostingClassifier/Regressor: n_estimators=int(50,300), learning_rate=loguniform(1e-3,0.3), max_depth=int(2,8)
- XGBClassifier/Regressor: n_estimators=int(50,300), learning_rate=loguniform(1e-3,0.3), max_depth=int(2,8)
- LogisticRegression: C=loguniform(1e-4,1e4)
- KNeighborsClassifier: n_neighbors=int(1,30)

Return valid JSON:
{{
    "new_imports": "import optuna\\nfrom sklearn.model_selection import cross_val_score\\nimport optuna.logging",
    "optuna_implementation": "def objective(trial):\\n    ...\\n\\nmodel = {model_type}(**best_params)\\n{pipeline_var} = {pipeline_str}"
}}
"""


def leader_id(best_solution: dict | None) -> str:
    """Krotki odcisk kodu lidera. Pozwala rozpoznac proby tej samej akcji wobec tego
    samego lidera - przy T = 0 daja one ten sam program, wiec trzeba je jawnie wykluczyc."""
    import hashlib
    code = (best_solution or {}).get("generated_code") or ""
    return hashlib.md5(code.encode("utf-8")).hexdigest()[:10] if code else ""


def create_tried_on_leader_note(change_focus: str, attempts: list) -> str:
    """Proby tej samej akcji wobec obecnego lidera.

    Zmierzone na vehicle (qwen 3.8, T = 0, 31.10.2026): lider stal przez 24 iteracje,
    a kazde 'ensemble' dawalo ten sam zespol (0,7790 cztery razy). Ogolna lista prob
    w prompcie nie wystarczala - model nie wiazal jej z zamowiona akcja.
    """
    if not attempts:
        return ""
    lines = []
    for a in attempts[-5:]:
        if a.get("accuracy") is not None:
            wynik = f"{a['accuracy']:.4f}"
        else:
            wynik = a.get("status") or "brak wyniku"
            if a.get("reason"):
                wynik += f" ({a['reason']})"
        lines.append(f"  - iteration {a.get('iteration')}: {a.get('readable', '')} -> {wynik}")
    return (f"\nTHE ACTION '{change_focus}' WAS ALREADY APPLIED TO THIS SAME LEADER "
            f"{len(attempts)} time(s):\n" + "\n".join(lines) +
            "\nNone of these beat the leader. Decoding is deterministic, so repeating the same "
            "idea gives the same result. Implement the SAME action in a substantively DIFFERENT "
            "way (different components, method or values) - not a re-wording of the above.\n")


def create_tuning_prompt(current_code: str, model_type: str) -> str:
    """Strojenie zgodne z obecnym protokolem oceny.

    Stary prompt Optuny zakladal, ze przed sekcja HYPERPARAMETERS istnieje X_train.
    Od wprowadzenia stalego protokolu 10-fold nie istnieje: szablon klonuje `model`
    i dopasowuje go w kazdym foldzie. Strojenie musialo wiec padac na NameError
    (qwen 3/3, Haiku 0 popraw na 33). Tu strojenie siedzi WEWNATRZ estymatora,
    co daje uczciwa zagniezdzona walidacje krzyzowa.
    """
    current_hp = extract_section(current_code, "HYPERPARAMETERS") or ""
    return f"""
You are an ML expert. Your ONLY task is to make the current model TUNE ITS OWN hyperparameters.

THE EXISTING CODE:
```python
{current_code}
```

CURRENT HYPERPARAMETERS SECTION (you will replace it):
```python
{current_hp}
```

CURRENT MODEL: {model_type}

HOW EVALUATION WORKS (fixed, you cannot change it):
- There is NO X_train / y_train / train_test_split anywhere in this script. Do NOT reference them.
- After your section, the framework clones `model` and fits it from scratch inside each of 10
  outer folds. So `model` must be an UNFITTED estimator. Do NOT call fit() and do NOT touch data.

YOUR TASK - write the new HYPERPARAMETERS section:
1. Build exactly the same pipeline as now (same preprocessing steps, same step names, same
   classifier) and call it `base`.
2. Set `model = RandomizedSearchCV(base, param_distributions=..., n_iter=20,
   cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42), scoring='accuracy',
   random_state=42, n_jobs=1, refit=True)`.
3. Parameter names must use the pipeline step prefix, e.g. 'classifier__C'.
   Use scipy.stats.loguniform / randint for continuous / integer ranges.
4. Search space for {model_type} (tune the parameters that matter most):
   - LogisticRegression: C loguniform(1e-3, 1e3)
   - SVC: C loguniform(1e-2, 1e3), gamma loguniform(1e-4, 1e0), kernel 'rbf'
   - KNeighborsClassifier: n_neighbors randint(1, 40), weights ['uniform', 'distance']
   - RandomForest/ExtraTrees: n_estimators randint(100, 500), max_features [ 'sqrt', 0.3, 0.6, 1.0 ],
     min_samples_leaf randint(1, 8)
   - HistGradientBoosting: learning_rate loguniform(1e-2, 0.2), max_leaf_nodes randint(8, 64),
     l2_regularization loguniform(1e-2, 1e1); set early_stopping=True on the classifier
   - XGB/LightGBM/GradientBoosting: learning_rate loguniform(1e-2, 0.2), max_depth randint(2, 8),
     n_estimators randint(100, 500), subsample [0.6, 0.8, 1.0]
   Boosting with a high learning rate and almost no regularization can DIVERGE on a refit
   (accuracy collapsing to ~0.3 on one outer fold), so keep these upper bounds.
   - other models: the 2-3 parameters known to matter most.
   Tune AT MOST 3 parameters in total. Every candidate is refitted 3 x n_iter times inside each
   of the 10 outer folds, so cost multiplies fast.
   If the classifier is a VotingClassifier/StackingClassifier: tune ONE member only (the
   strongest single model), at most 2 of its parameters, via its nested name (e.g.
   'classifier__svc__C'), and use n_iter=8. Do not tune the final_estimator.
5. Keep every estimator deterministic (random_state=42 where supported), n_jobs=1 inside members.

Return ONLY valid JSON:
{{
    "new_imports": "from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold\nfrom scipy.stats import loguniform, randint",
    "new_hyperparameters_code": "base = Pipeline(...)\nmodel = RandomizedSearchCV(base, ...)"
}}
"""


def create_start_from_probe_note(portfolio_results: list | None) -> str:
    """Iteracja 0 zaczyna od najlepszego zmierzonego punktu sondy.

    Zmierzone na vehicle (31.10.2026): sonda dala LogisticRegression + StandardScaler 0,7932,
    a kod startowy uzyl RobustScaler z planu cech (0,7885). Petla zaczynala ponizej sondy
    i zysk wobec sondy byl ujemny, zanim cokolwiek sprobowala.
    """
    if not portfolio_results:
        return ""
    best = portfolio_results[0]
    return (f"\nMANDATORY STARTING POINT: the measured best pipeline on this data is "
            f"{best['model']} with {best['scaler']} ({best['accuracy']:.4f}, {best.get('n_splits', 10)}-fold). "
            f"The initial script MUST use exactly this classifier with default hyperparameters "
            f"and exactly this scaler (and only the imputation/encoding the data needs). "
            f"This overrides any scaler or algorithm suggested below.\n")


def create_optuna_full_script_prompt(user_objective: str, data_analysis: dict, target_analysis: dict,
                                      feature_engineering: dict, model_type: str):
    """Generate a complete fresh script with Optuna built-in from scratch."""
    target_variable = target_analysis.get("target_variable", "target")

    return f"""
You are an expert Python ML Engineer. Generate a COMPLETE Python script with Optuna hyperparameter optimization built-in from scratch.

User objective: {user_objective}
Target Variable: {target_variable}
Data profile: {data_analysis.get('profile', '')}
Available columns: {data_analysis.get('columns', [])}
Dataset size: {data_analysis.get('data_length', 'unknown')} samples

FEATURE ENGINEERING (use exactly):
- Plan: {feature_engineering.get('plan', '')}
- Preprocessing Steps: {feature_engineering.get('preprocessing_steps', [])}
- Scaling Method: {feature_engineering.get('scaling_method', 'StandardScaler')}
- Encoding Method: {feature_engineering.get('encoding_method', '')}
- Features to Drop: {feature_engineering.get('features_to_drop', [])}

BEST MODEL SO FAR: {model_type}

INSTRUCTIONS:
1. Implement the feature engineering exactly as specified above.
2. Use {model_type} as the model — do NOT change the algorithm.
3. Wrap hyperparameter search in an Optuna objective function with 30 trials.
3a. REPRODUCIBILITY: At the top of the script (after imports), set seeds:
    import random; import numpy as np; RANDOM_SEED = 42; random.seed(RANDOM_SEED); np.random.seed(RANDOM_SEED)
    Every model, train_test_split, and cross_val_score call MUST use random_state=42.
4. Use smart search space for {model_type}:
   - SVC: C (loguniform 1e-3 to 1e3), gamma (loguniform 1e-4 to 1e1), keep kernel='rbf'
   - RandomForest: n_estimators (int 50-500), max_depth (int 3-20 or None), min_samples_split (int 2-10)
   - GradientBoosting: n_estimators (int 50-300), learning_rate (loguniform 1e-3 to 0.3), max_depth (int 2-8)
   - XGBoost: n_estimators (int 50-300), learning_rate (loguniform 1e-3 to 0.3), max_depth (int 2-8), subsample (0.5-1.0)
   - KNN: n_neighbors (int 1-30), weights (categorical: uniform/distance)
   - LogisticRegression: C (loguniform 1e-4 to 1e4), solver (categorical)
5. suppress optuna logs: optuna.logging.set_verbosity(optuna.logging.WARNING)
6. After optimization, retrain the final model on full X_train with best params.
7. Save feature importance to feature_importance.json.
8. Print metrics as: "Accuracy: {{value}}" etc.
9. Follow ALL data flow rules (drop columns before selecting col lists, guard categorical_cols, etc.)

MANDATORY CODE STRUCTURE with all marker sections.

Return ONLY valid JSON with a SINGLE field (the framework extracts sections from the markers):
{{
    "generated_code": "complete Python script with Optuna"
}}
"""