def target_agent_prompt(user_objective: str, data_analysis: dict, data_for_analysis: str,
                        measurements: str = "") -> str:
    return f"""
    User objective: {user_objective}

    Analyze this data for target variable selection:

    Data profile: {data_analysis.get('profile', '')}
    Available columns: {data_analysis.get('columns', [])}
    Data types: {data_analysis.get('types', '')}
    Missing data info: {data_analysis.get('missing', '')}
    Outliers info: {data_analysis.get('outliers_info', '')}

    Dataset details:
    {data_for_analysis}

    Perform:
    1. Analyze each column as potential target variable considering user's objective
    2. Check correlations and relationships between variables
    3. Determine if this is classification or regression problem based on user goal
    4. Recommend the most likely target variable with reasoning that aligns with user objective
    5. **DETERMINE METRICS:**

       CRITICAL NAMING RULE: Metric names must match EXACTLY how sklearn outputs them.

       When user mentions ROC-AUC, AUC-ROC, AUC, or ROC → use "roc_auc"
       When user mentions F1-score, F1 score → use "f1_score"
       When user mentions accuracy → use "accuracy" (lowercase)
       When user mentions precision → use "precision" (lowercase)
       When user mentions recall → use "recall" (lowercase)
       When user mentions MSE → use "mse" (lowercase)
       When user mentions MAE → use "mae" (lowercase)

       Do NOT use underscores or hyphens. Use spaces where sklearn uses spaces.

       PRIMARY METRIC: 
       - The ONE metric to optimize and use as STOP CONDITION
       - **CRITICAL**: If user says "X is your stop condition" or "stop when X reaches Y", then X MUST be the primary_metric
       - If user says "with accuracy of 97%, accuracy is your stop condition" → primary_metric MUST be "accuracy"
       - target_value should match what user specified for this metric

       SECONDARY METRICS: Other metrics user wants to track (but NOT the stop condition)


    6. **RECOMMEND ALGORITHMS** based on data characteristics:

       Analyze the data structure and recommend the TOP 3 most suitable algorithms.

{measurements}
       If the MEASURED block above is present, it OVERRIDES every heuristic: a linear model
       already winning means recommend LogisticRegression / LinearSVC first, regardless of
       dimensionality; a large non-linearity gain means tree ensembles or kernel methods.
       Only when no measurements are available, fall back to general heuristics
       (linear vs non-linear separability, sample size, class imbalance, mixed types).

       For each recommended algorithm provide:
       - The sklearn/xgboost import
       - Suggested initial hyperparameters for this dataset size
       - Why it suits this specific problem

    Return ONLY valid JSON in this exact format. The values below are PLACEHOLDERS
    describing what goes in each field - do not copy them. Every value must be derived
    from THIS dataset and THIS objective:
    {{
        "target_variable": "<exact column name from the data>",
        "problem_type": "<classification | regression>",
        "target_analysis": "<reasoning for target selection and problem type>",
        "primary_metric": "<the metric named in the user objective, e.g. accuracy>",
        "metric_direction": "<maximize | minimize>",
        "target_value": <numeric threshold from the objective, if given>,
        "metric_reasoning": "<why this metric follows from the objective>",
        "secondary_metrics": ["<other metrics the objective asks for>"],
        "recommended_algorithms": [
            {{
                "name": "<sklearn/xgboost/lightgbm class name>",
                "reason": "<why THIS dataset's measured properties favour it - cite the numbers>",
                "import": "<import statement>",
                "model_code": "<constructor call with parameters you choose for this dataset>"
            }}
        ]
    }}
    Give exactly three entries in recommended_algorithms, ordered by expected performance.
    """