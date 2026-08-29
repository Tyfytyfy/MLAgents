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


    6. **RECOMMEND ALGORITHMS** based on data characteristics:

       Analyze the data structure and recommend the TOP 3 most suitable algorithms.

       PRIORITY: if the data analysis contains a MEASURED non-linearity gain, it OVERRIDES
       the heuristics below. A gain <= 0 means a linear model already wins on this dataset -
       recommend LogisticRegression / LinearSVC first, regardless of dimensionality. A gain
       >= 0.05 means tree ensembles or kernel methods. The heuristics apply only when no
       measurement is available.

       Consider:
       - LINEAR vs NON-LINEAR separability: If user mentions "circular", "concentric", "non-linear",
         "interleaving", or if data has low feature-target correlation → NON-LINEAR algorithms needed
         (SVM RBF, KNeighbors, MLP, GradientBoosting, XGBoost)
       - LINEAR problems: LogisticRegression, LinearSVC, Ridge work well
       - HIGH DIMENSIONAL data (many features): RandomForest, XGBoost, GradientBoosting
       - SMALL datasets (<500 samples): KNeighbors, SVM, simple models preferred
       - LARGE datasets (>10k samples): XGBoost, LightGBM, LogisticRegression
       - CLASS IMBALANCE: GradientBoosting, XGBoost with scale_pos_weight
       - MIXED data types: GradientBoosting, XGBoost handle these well

       For each recommended algorithm provide:
       - The sklearn/xgboost import
       - Suggested initial hyperparameters for this dataset size
       - Why it suits this specific problem

    Return ONLY valid JSON in this exact format:
    {{
        "target_variable": "recommended_column_name",
        "problem_type": "classification or regression",
        "target_analysis": "detailed reasoning for target selection and problem type",
        "primary_metric": "roc auc",
        "metric_direction": "maximize",
        "target_value": 0.70,
        "metric_reasoning": "why this is the primary metric",
        "secondary_metrics": ["accuracy"],
        "recommended_algorithms": [
            {{
                "name": "SVC",
                "reason": "Non-linear kernel handles circular decision boundary",
                "import": "from sklearn.svm import SVC",
                "model_code": "model = SVC(kernel='rbf', C=1.0, gamma='scale', probability=True, random_state=42)"
            }},
            {{
                "name": "KNeighborsClassifier",
                "reason": "Instance-based, naturally handles non-linear boundaries",
                "import": "from sklearn.neighbors import KNeighborsClassifier",
                "model_code": "model = KNeighborsClassifier(n_neighbors=5, weights='distance')"
            }},
            {{
                "name": "GradientBoostingClassifier",
                "reason": "Ensemble method captures complex patterns",
                "import": "from sklearn.ensemble import GradientBoostingClassifier",
                "model_code": "model = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, random_state=42)"
            }}
        ]
    }}
    """