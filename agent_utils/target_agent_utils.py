def target_agent_prompt(user_objective: str, data_analysis: dict, data_for_analysis: str) -> str:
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

       When user mentions ROC-AUC, AUC-ROC, AUC, or ROC → use "roc auc" (lowercase with space)
       When user mentions F1-score, F1 score → use "f1" (lowercase)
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


    Return ONLY valid JSON in this exact format:
    {{
        "target_variable": "recommended_column_name",
        "problem_type": "classification or regression",
        "target_analysis": "detailed reasoning for target selection and problem type",
        "primary_metric": "roc auc",
        "metric_direction": "maximize",
        "target_value": 0.70,
        "metric_reasoning": "why this is the primary metric",
        "secondary_metrics": ["accuracy"]
    }}
    """