from states.data_state import MLState


def create_question_generation_prompt(state: MLState, sorted_features: list) -> str:
    return  f"""
    You are a domain expert analyst. Your task is to generate research questions to validate the model's most important features.

    DATASET CONTEXT FROM USER:
    {state.get("dataset_description", "")}

    Problem: { state.get("target_analysis", {}).get("problem_type", "")} of {state.get("target_analysis", {}).get("target_variable", "")}

    Model's TOP Features by Importance (RAW from model):
    {dict(sorted_features)}

    CRITICAL: Understanding Feature Transformations
    The features above may contain TRANSFORMED names from preprocessing:

    1. OneHotEncoding: feature_0, feature_1, feature_2
       - Example: cp_0, cp_1, cp_2 are all from original feature "cp" (chest pain type)
       - YOUR JOB: Ask about "cp" (the original), not "cp_0"

    2. Statistical aggregations: worst_X, mean_X, X_se
       - Example: worst_area, mean_area, area_se are all from "area"
       - YOUR JOB: Ask about "area" (the base measurement), not "worst_area"

    3. If you see multiple similar features with suffixes, they're likely from ONE original feature
       - Group them mentally and ask about the original concept
    4. Use domain-appropriate terminology:
       - Medical data: "clinically validated", "proven in clinical studies"
       - Manufacturing/Industrial: "industrially validated", "proven in condition monitoring research"
       - Finance: "empirically validated", "proven in econometric studies"
       - Adapt language to the domain identified in step 1
    
    Example question formats:
    GOOD: "Is nucleus area a validated biomarker for breast cancer malignancy in pathology?"
    BAD: "How does area correlate with malignancy?"
    
    GOOD: "Are concave points on nucleus contour clinically proven predictors of tumor malignancy?"
    BAD: "What role do concave points play in diagnosis?"

    Your task:
    1. ANALYZE the feature names - identify which ones are transformed versions of the same original feature
    2. GROUP related features (e.g., cp_0, cp_1, cp_2 → "cp")
    3. Generate 5 research questions about the TOP 5 ORIGINAL features (after grouping)
    4. Use domain-appropriate terminology from the dataset context

    Example transformation logic:
    - worst_area, mean_area → ask about "nucleus area" or just "area"
    - cp_0, cp_1, cp_2, cp_3 → ask about "chest pain type (cp)"
    - thal_1, thal_2, thal_3 → ask about "thalassemia test results (thal)"

    Return ONLY valid JSON:
    {{
        "domain": "identified domain",
        "dataset_context": "what the data represents",
        "questions": [
            "question about ORIGINAL feature #1",
            "question about ORIGINAL feature #2",
            "question about ORIGINAL feature #3",
            "question about ORIGINAL feature #4",
            "question about ORIGINAL feature #5"
        ],
        "features_to_validate": ["original_feature1", "original_feature2", ...]
    }}

    Ask about BASE features, not their transformed versions!
    """

def create_question_generation_return_state(state: MLState, total_tokens: int, feature_importance: dict,
                                            parsed_result: dict) -> MLState:
    return {
        "data_file_path": state.get("data_file_path", ""),
        "data_summary": state.get("data_summary", ""),
        "user_objective": state.get("user_objective", ""),
        "dataset_description": state.get("dataset_description", ""),
        "max_debug_attempts": state.get("max_debug_attempts", 3),
        "debug_count": state.get("debug_count", 0),
        "dataset_name": state.get("dataset_name", ""),
        "iteration_count": state.get("iteration_count", 0),
        "max_iterations": state.get("max_iterations", 3),
        "improvement_history": state.get("improvement_history", []),
        "messages": state.get("messages", []),
        "data_analysis": state.get("data_analysis", {}),
        "target_analysis": state.get("target_analysis", {}),
        "optimization_config": state.get("optimization_config"),
        "feature_engineering": state.get("feature_engineering", {}),
        "solution_history": state.get("solution_history", []),
        "current_best_solution": state.get("current_best_solution"),
        "change_focus": state.get("change_focus"),
        "execution_time": state.get("execution_time"),
        "total_tokens": state.get("total_tokens", 0) + total_tokens,
        "feature_importance": feature_importance,
        "validation_questions": parsed_result,
        "research_results": state.get("research_results", []),
        "search_validation_results": state.get("search_validation_results", []),
    }