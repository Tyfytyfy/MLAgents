from datetime import timedelta

from mlagents.codegen.evaluation_template import hide_test
from mlagents.state import MLState, ExplanationMessage


def create_explanation_return_state(state: MLState, message: ExplanationMessage, response, duration) -> MLState:
    total_tokens = 0
    if response is not None:
        total_tokens = response.usage_metadata.get('total_tokens', 0)
    return {
        "data_file_path": state["data_file_path"],
        "data_summary": state["data_summary"],
        "user_objective": state["user_objective"],
        "dataset_description": state.get("dataset_description", ""),
        "max_debug_attempts": state.get("max_debug_attempts", 3),
        "debug_count": state.get("debug_count", 0),
        "dataset_name": state.get("dataset_name", ""),
        "iteration_count": state.get("iteration_count", 0),
        "max_iterations": state.get("max_iterations", 3),
        "improvement_history": state.get("improvement_history", []),
        "messages": state.get("messages", []) + [message],
        "data_analysis": state.get("data_analysis", {}),
        "target_analysis": state.get("target_analysis", {}),
        "optimization_config": state.get("optimization_config"),
        "feature_engineering": state.get("feature_engineering", {}),
        "solution_history": state.get("solution_history", []),
        "current_best_solution": state.get("current_best_solution"),
        "change_focus": state.get("change_focus"),
        "execution_time": state.get("execution_time", timedelta(0)) + timedelta(seconds=duration),
        "total_tokens": state.get("total_tokens", 0) + total_tokens,
        "feature_importance": state.get("feature_importance", {}),
        "validation_questions": state.get("validation_questions", {}),
        "research_results": state.get("research_results", []),
        "search_validation_results": state.get("search_validation_results", {})
    }

def create_passed_explanation_state(state: MLState, response, duration) -> MLState:
    total_tokens = 0
    if response is not None:
        total_tokens = response.usage_metadata.get('total_tokens', 0)
    return {
        "data_file_path": state["data_file_path"],
        "data_summary": state["data_summary"],
        "user_objective": state["user_objective"],
        "dataset_description": state.get("dataset_description", ""),
        "iteration_count": state.get("iteration_count", 0),
        "max_debug_attempts": state.get("max_debug_attempts", 3),
        "debug_count": state.get("debug_count", 0),
        "dataset_name": state.get("dataset_name", ""),
        "max_iterations": state.get("max_iterations", 3),
        "improvement_history": state.get("improvement_history", []),
        "messages": state.get("messages", []),
        "data_analysis": state.get("data_analysis", {}),
        "target_analysis": state.get("target_analysis", {}),
        "optimization_config": state.get("optimization_config"),
        "feature_engineering": state.get("feature_engineering", {}),
        "solution_history": [],
        "current_best_solution": None,
        "change_focus": None,
        "execution_time": state.get("execution_time", timedelta(0)) + timedelta(seconds=duration),
        "total_tokens": state.get("total_tokens", 0) + total_tokens,
        "feature_importance": state.get("feature_importance", {}),
        "validation_questions": state.get("validation_questions", {}),
        "research_results": state.get("research_results", []),
        "search_validation_results": state.get("search_validation_results", {})
    }

def create_explanation_agent_prompt(state: MLState, model_type: str, validation_results: dict, execution_results: dict,
                                    feature_importance: dict, search_validation: dict, validation_questions: dict) -> str:
    return f"""
Explain this successful ML model using REAL feature importance data and LITERATURE VALIDATION:

User Objective: {state['user_objective']}

CONFIRMED MODEL TYPE: {model_type}

Model Performance:
- Validation Status: {validation_results.get('validation_status', '')}
- Model Metrics: {hide_test(execution_results.get('model_metrics', {}))}
- Model Assessment: {validation_results.get('model_assessment', '')}

REAL FEATURE IMPORTANCE (extracted from the {model_type} model):
{feature_importance}

LITERATURE VALIDATION RESULTS:
Domain: {validation_questions.get('domain', '')}

Feature Validation from Scientific Literature:
{search_validation.get('validation_results', {})}

Overall Literature Alignment: {search_validation.get('overall_alignment', '')}
Red Flags from Literature: {search_validation.get('red_flags', [])}

Dataset Context:
- Problem Type: {state.get('target_analysis', {}).get('problem_type', '')}
- Target Variable: {state.get('target_analysis', {}).get('target_variable', '')}
- Features: {state.get('data_analysis', {}).get('columns', [])}
- Data Types: {state.get('data_analysis', {}).get('types', '')}

Your task:
1. Explain how {model_type} works and why these importance scores make sense
2. CRITICALLY COMPARE model findings with literature validation:
   - Which features are CONFIRMED by literature (literature_consensus: "confirmed")
   - Which features CONTRADICT literature (model says important, literature says not)
   - Which features have WEAK evidence (model says important, literature unclear)
3. Cite specific evidence from search_validation results
4. Flag any discrepancies between model and established domain knowledge

Return ONLY valid JSON:
{{
    "feature_importance": {feature_importance if feature_importance else {"note": "No real feature importance available"}},
    "model_explanation": "explanation of {model_type}, why it chose these features, and how it aligns/differs from literature",
    "domain_validation": "CRITICAL assessment combining model results with literature evidence. For each top feature, state: (1) what model found, (2) what literature says, (3) if they agree or conflict. Include evidence from sources.",
    "literature_alignment_score": "high/medium/low - based on how well model aligns with scientific consensus",
    "concerns": ["list any features where model contradicts established knowledge"]
}}

Be critical - if model disagrees with literature, say so explicitly with evidence.
"""