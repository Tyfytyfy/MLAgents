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
    print("=== DIABETES DATASET ANALYSIS WITH SOLUTION TRACKING ===")

    diabetes_qt = pd.read_csv('diabetes_dataset.csv')
    print("Dataset preview:")
    print(diabetes_qt.head())
    print(f"Dataset shape: {diabetes_qt.shape}")
    print()

    workflow = create_ml_workflow()
    csv_string = diabetes_qt.to_csv(index=False)
    data_summary = create_data_summary_from_string(csv_string)
    print(f"DATA SUMMARY !!!! : {data_summary} !!!! ")

    initial_state = {
        "data_file_path": "diabetes_dataset.csv",
        "data_summary": data_summary,
        "user_objective": "I want to classify if diabetes is diagnosed with auc-roc of 70%, include accuracy",
        "iteration_count": 0,
        "max_iterations": 15,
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
            This dataset contains 100,000 synthetic patient records designed for diabetes risk prediction, generated using statistical distributions inspired by real-world medical research.
            It includes demographic, lifestyle, and detailed clinical data to reflect realistic health patterns.

            Features include:
            - Demographics:
                - Age: Patient age (18–90 years).
                - Gender: Male, Female, Other.
                - Ethnicity: Cultural background (White, Hispanic, Black, Asian, Other).
                - Socioeconomic: Education level, Income level, and Employment status.
            - Lifestyle Habits:
                - Smoking Status: Never, Former, Current.
                - Alcohol Consumption: Number of drinks per week.
                - Physical Activity: Minutes of exercise per week.
                - Diet Score: A score from 0 to 10 indicating diet quality.
                - Sleep & Screen Time: Daily hours of sleep and screen usage.
            - Medical History:
                - Family History: Whether family members had diabetes (0/1).
                - Chronic Conditions: History of Hypertension or Cardiovascular issues (0/1).
            - Clinical Measurements:
                - Anthropometrics: BMI and Waist-to-hip ratio.
                - Vitals: Systolic/Diastolic BP and Resting Heart Rate.
                - Lab Results: Total Cholesterol, HDL, LDL, Triglycerides, Fasting Glucose, Post-prandial Glucose, Insulin levels, and HbA1c.
            - Outcomes (Potential Targets):
                - Diabetes Risk Score: A calculated score (0–100).
                - Diabetes Stage: Specific classification (No Diabetes, Pre-Diabetes, Type 1, Type 2, Gestational).
                - Diagnosed Diabetes: Binary indicator of diagnosis (0 = No, 1 = Yes).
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