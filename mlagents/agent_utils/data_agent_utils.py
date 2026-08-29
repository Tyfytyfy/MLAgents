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
    5. CRITICAL: Identify data type constraints. Note if categorical columns contain strings that would require encoding before numerical operations.
    6. INTERPRET the MEASURED FEATURE RELATIONS section if present. These are computed
       numbers, not estimates - do not restate them, draw conclusions from them:
       - which features carry signal and which are noise (zero-information)
       - which features are redundant (high correlation with another feature)
       - whether the relationship is linear or non-linear, from the non-linearity gain
       Feature names may be meaningless (V1, V2, ...); the measurements are not.

    Return ONLY valid JSON in this exact format:
    {{
        "profile": "brief description of the dataset in context of user objective",
        "columns": ["col1", "col2", "col3"],
        "types": "description of data types",
        "missing": "A complete text list of ALL columns containing NaNs, including their counts and data types.",
        "outliers": "outlier data analysis",
        "class_balance": "State the class distribution and note if categorical target requires encoding.",
        "signal": "Which features carry signal, which are noise, which are redundant. Base this on the measured relations, not on column names.",
        "linearity": "Is the relationship linear or non-linear, and what does that imply for algorithm choice? Quote the measured non-linearity gain."
    }}
    """