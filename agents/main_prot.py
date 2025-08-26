import pandas as pd
from io import StringIO
from dotenv import load_dotenv

from utils.print_details import display_explanation_results, display_validation_results, \
    display_feature_engineering_results, display_target_analysis_results, display_data_analysis_results, \
    display_improvement_details, display_solution_tracking_details
from workflow import create_ml_workflow, get_analysis_results, get_validation_results, get_explanation_results, \
    get_improvement_results, get_execution_results
from utils.data_utils import create_data_summary_from_string

load_dotenv()

def main():
    print("=== WINE QUALITY DATASET ANALYSIS WITH SOLUTION TRACKING ===")

    wine_qt = pd.read_csv('WineQT.csv')
    print("Dataset preview:")
    print(wine_qt.head())
    print(f"Dataset shape: {wine_qt.shape}")
    print()

    workflow = create_ml_workflow()
    csv_string = wine_qt.to_csv(index=False)
    data_summary = create_data_summary_from_string(csv_string)

    initial_state = {
        "data_file_path": "WineQT.csv",
        "data_summary": data_summary,
        "user_objective": "I want to classify wine quality with accuracy of 70%",
        "iteration_count": 0,
        "max_iterations": 3,
        "improvement_history": [],
        "messages": [],
        "data_analysis": {},
        "target_analysis": {},
        "feature_engineering": {},
        "solution_history": [],
        "current_best_solution": None,
        "change_focus": None
    }

    print("Running ML workflow analysis with solution tracking...")
    result = workflow.invoke(initial_state, {"recursion_limit": 50})

    analysis = get_analysis_results(result)
    validation = get_validation_results(result)
    explanation = get_explanation_results(result)
    improvement = get_improvement_results(result)

    print("\n=== FINAL ANALYSIS RESULTS ===")

    data_analysis = analysis["data_analysis"]
    print(f"Profile: {data_analysis.get('profile', '')}")
    print(f"Columns: {data_analysis.get('columns', [])}")
    print(f"Types: {data_analysis.get('types', '')}")
    print(f"Missing: {data_analysis.get('missing', '')}")

    target_analysis = analysis["target_analysis"]
    print(f"Target Variable: {target_analysis.get('target_variable', '')}")
    print(f"Problem Type: {target_analysis.get('problem_type', '')}")
    print(f"Target Analysis: {target_analysis.get('analysis', '')}")

    feature_engineering = analysis["feature_engineering"]
    print(f"Feature Plan: {feature_engineering.get('plan', '')}")
    print(f"Preprocessing Steps: {feature_engineering.get('preprocessing_steps', [])}")
    print(f"Encoding Method: {feature_engineering.get('encoding_method', '')}")
    print(f"Scaling Method: {feature_engineering.get('scaling_method', '')}")
    print(f"Features to Drop: {feature_engineering.get('features_to_drop', [])}")

    print(f"\n=== MODEL VALIDATION RESULTS ===")
    print(f"Validation Status: {validation['validation_status']}")
    print(f"Requirements Met: {validation['requirements_met']}")
    print(f"Assessment: {validation['model_assessment']}")
    print(f"Suggestions: {validation['improvement_suggestions']}")

    print(f"\n=== MODEL EXPLANATION RESULTS ===")
    print(f"Feature Importance: {explanation['feature_importance']}")
    print(f"Model Explanation: {explanation['model_explanation']}")
    print(f"Domain Validation: {explanation['domain_validation']}")

    display_solution_tracking_details(analysis, result)
    display_improvement_details(improvement)

    return result


if __name__ == "__main__":
    main()