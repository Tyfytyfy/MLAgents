from states.data_state import MLState


def create_search_validator_prompt(state: MLState, domain: str, sorted_features: list) -> str:
    return f"""
    You are a research analyst validating ML model features against scientific literature.
    
    Domain: {domain}
    Features being validated: {state.get("feature_importance", {})}
    Model's feature importance rankings: {dict(sorted_features)}
    
    Research Results:
    {state.get("research_results", [])}
    
    Your task:
    For EACH feature that was researched:
    1. Analyze if the sources CONFIRM or CONTRADICT its importance
    2. Extract key evidence from snippets that supports or refutes the feature
    3. Rate confidence: "high" (multiple sources confirm), "medium" (some support), "low" (weak/no evidence), "contradicted" (sources say it's not important)
    4. Identify if model ranking aligns with literature consensus
    
    Return ONLY valid JSON:
    {{
        "validation_results": {{
            "feature1": {{
                "model_rank": 1,
                "model_importance": 0.15,
                "literature_consensus": "confirmed/partial/weak/contradicted",
                "evidence_summary": "brief summary of what sources say",
                "key_evidence": ["quote 1 from sources", "quote 2 from sources"],
                "confidence": "high/medium/low",
                "sources_count": 3
            }},
            ...
        }},
        "overall_alignment": "high/medium/low - overall assessment of model vs literature",
        "red_flags": ["list any features where model disagrees with literature"]
    }}
    
    Be critical - if sources don't clearly support a feature's importance, say so.
    Extract actual evidence from snippets, not generic statements.
    """

def create_search_validator_return_state(state: MLState, total_tokens: int, results: dict) -> MLState:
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
        "feature_importance": state.get("feature_importance", {}),
        "validation_questions": state.get("validation_questions", {}),
        "research_results": state.get("research_results", []),
        "search_validation_results": results
    }
