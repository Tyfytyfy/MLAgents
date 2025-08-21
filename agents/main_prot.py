import pandas as pd
from sklearn.datasets import load_iris
from io import StringIO
from dotenv import load_dotenv

from workflow import create_ml_workflow, get_analysis_results, get_validation_results, get_explanation_results, \
    get_improvement_results
from utils.data_utils import create_data_summary_from_string

load_dotenv()


def display_improvement_details(improvement_results):
    print("\n" + "=" * 50)
    print("IMPROVEMENT & ITERATION DETAILS")
    print("=" * 50)

    print(f"Total Iterations: {improvement_results['total_iterations']}")
    print(f"Max Iterations: {improvement_results['max_iterations']}")

    if improvement_results['improvement_history']:
        print(f"\nImprovement History:")
        for i, history_item in enumerate(improvement_results['improvement_history'], 1):
            print(f"  {i}. {history_item}")

    if improvement_results['improvement_attempts']:
        print(f"\nDetailed Improvement Attempts:")
        for i, attempt in enumerate(improvement_results['improvement_attempts'], 1):
            print(f"\n--- Attempt {i} ---")
            print(f"Root Cause: {attempt['root_cause_analysis']}")
            print(f"Improvement Plan: {attempt['improvement_plan']}")
            print(f"Recommended Actions:")
            for j, action in enumerate(attempt['recommended_actions'], 1):
                print(f"  {j}. {action}")
            print(f"Restart Point: {attempt['restart_point']}")
    else:
        print("\nNo improvement attempts needed - model succeeded on first try!")

    print("=" * 50)

def main():
    print("=== WINE QUALITY DATASET ANALYSIS ===")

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
        "user_objective": "I want to classify wine quality with accuracy of 75%",
        "iteration_count": 0,
        "max_iterations": 3,
        "improvement_history": [],
        "messages": [],
        "data_analysis": {},
        "target_analysis": {},
        "feature_engineering": {}
    }

    print("Running ML workflow analysis...")
    result = workflow.invoke(initial_state)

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

    display_improvement_details(improvement)

    return result


if __name__ == "__main__":
    main()