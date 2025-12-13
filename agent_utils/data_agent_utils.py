def data_agent_prompt(user_objective: str, data_for_analysis: str):
    return f"""
    User objective: {user_objective}

    Analyze this dataset:
    {data_for_analysis}

    Perform:
    1. Check class balance (analyze the categorical info provided)
    2. Identify NA values: DO NOT SUMMARIZE. List every single column with missing values.
    3. Generate descriptive statistics summary
    4. Consider the user's goal when analyzing the dataset structure
    5. CRITICAL: Analyze technical constraints. Specifically, warn if categorical columns (strings) prevent direct numerical operations like SMOTE without prior encoding.

    Return ONLY valid JSON in this exact format:
    {{
        "profile": "brief description of the dataset in context of user objective",
        "columns": ["col1", "col2", "col3"],
        "types": "description of data types",
        "missing": "A complete text list of ALL columns containing NaNs, including their counts and data types.",
        "outliers": "outlier data analysis",
        "class_balance": "State the balance AND explicit processing requirements (e.g., 'Must encode categorical variables BEFORE applying SMOTE because dataset contains strings')."    }}
    """

