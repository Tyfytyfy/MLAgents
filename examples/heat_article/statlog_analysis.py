from datetime import timedelta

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
    print("=== HEART-STATLOG DATASET ANALYSIS WITH SOLUTION TRACKING ===")

    heart = pd.read_csv('heart_statlog.csv')
    print("Dataset preview:")
    print(heart.head())
    print(f"Dataset shape: {heart.shape}")
    print()

    workflow = create_ml_workflow()
    csv_string = heart.to_csv(index=False)
    data_summary = create_data_summary_from_string(csv_string)

    initial_state = {
        "data_file_path": "heart_statlog.csv",
        "data_summary": data_summary,
        "user_objective": "I want to classify presence or absence of heart disease with accuracy of 80% with 10-fold cross validation",
        "iteration_count": 0,
        "max_iterations": 10,
        "improvement_history": [],
        "messages": [],
        "data_analysis": {},
        "target_analysis": {},
        "feature_engineering": {},
        "solution_history": [],
        "current_best_solution": None,
        "change_focus": None,
        "execution_time": timedelta(0),
        "total_tokens": 0,
        "dataset_description": """
        This is the Heart-Statlog dataset from Cleveland Clinic Foundation.
        Contains 270 patient records described by 13 clinical features for heart disease prediction.

        Clinical features measured:
        - Age: Age in years
        - Sex: Gender (1 = male, 0 = female)
        - Chest: Chest pain type (categorical)
        - Resting Blood Pressure: Resting blood pressure (mm Hg)
        - Serum Cholesterol: Serum cholesterol level (mg/dL)
        - Fasting Blood Sugar: Fasting blood sugar > 120 mg/dL (1 = true, 0 = false)
        - Resting Electrocardiographic: Resting electrocardiographic results (categorical)
        - Maximum Heart Rate: Maximum heart rate achieved
        - Exercise Induced Angina: Exercise induced angina (1 = yes, 0 = no)
        - Old Peak: ST depression induced by exercise relative to rest
        - Slope: Slope of the peak exercise ST segment
        - Number of Major Vessels: Number of major vessels colored by fluoroscopy (0-3)
        - Thalassemia: Thalassemia type (categorical)

        Data collected by Cleveland Clinic Foundation for cardiovascular disease research.
        Dataset contains 150 patients without heart disease and 120 patients with heart disease.

        Medical context:
        - Features selected by cardiologists as clinically relevant for heart disease diagnosis
        - ST segment changes and exercise-induced symptoms are key diagnostic indicators
        - Chest pain type and electrocardiographic results provide critical diagnostic information
        - Major vessel involvement and thalassemia indicate cardiovascular system health

        Goal: predict presence (selector code = 2) or absence (selector code = 1) of heart disease
        based on diagnostic measurements to enable early detection and intervention.
        """
    }

    print("Running ML workflow analysis with solution tracking...")
    result = workflow.invoke(initial_state, {"recursion_limit": 50})

    analysis = get_analysis_results(result)
    validation = get_validation_results(result)
    explanation = get_explanation_results(result)
    improvement = get_improvement_results(result)

    print("\n=== FINAL ANALYSIS RESULTS ===")

    display_data_analysis_results(analysis["data_analysis"])

    display_target_analysis_results(analysis["target_analysis"])

    display_feature_engineering_results(analysis["feature_engineering"])

    display_validation_results(validation)

    display_explanation_results(explanation)

    display_solution_tracking_details(analysis, result)
    display_improvement_details(improvement)
    print(f"EXECUTION TIME!: {analysis['execution_time']}")
    print(f"TOTAL TOKENS: {analysis['total_tokens']}")
    return result


if __name__ == "__main__":
    main()