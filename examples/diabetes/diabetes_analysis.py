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

    diabetes = pd.read_csv('diabetes.csv')
    print("Dataset preview:")
    print(diabetes.head())
    print(f"Dataset shape: {diabetes.shape}")
    print()

    workflow = create_ml_workflow()
    csv_string = diabetes.to_csv(index=False)
    data_summary = create_data_summary_from_string(csv_string)

    initial_state = {
        "data_file_path": "diabetes.csv",
        "data_summary": data_summary,
        "user_objective": "I want to classify potential diabetes patients with accuracy of 80% with 10-fold cross validation",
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
        This is the Pima Indians Diabetes dataset from clinical medical research.
        Contains 768 patient records from Pima Indian women aged 21 and older with 8 clinical measurements.

        Clinical features measured:
        - Pregnancies: Number of times pregnant
        - Glucose: Plasma glucose concentration at 2 hours in an oral glucose tolerance test (mg/dL)
        - BloodPressure: Diastolic blood pressure (mm Hg)
        - SkinThickness: Triceps skin fold thickness (mm)
        - Insulin: 2-Hour serum insulin (mu U/ml)
        - BMI: Body mass index (weight in kg/(height in m)^2)
        - DiabetesPedigreeFunction: Diabetes pedigree function (genetic/hereditary risk score)
        - Age: Age in years

        All patients are females of Pima Indian heritage, a population with high incidence of diabetes.
        Data collected by the National Institute of Diabetes and Digestive and Kidney Diseases.

        Medical context:
        - Oral glucose tolerance test (OGTT) is a standard diagnostic procedure for diabetes
        - Features were selected by endocrinologists as clinically relevant diabetes risk factors
        - BMI, glucose levels, and age are established predictors in clinical diabetes screening
        - Pedigree function quantifies genetic predisposition based on family history

        Goal: predict diabetes onset (Outcome variable: 1=diabetes, 0=no diabetes) based on diagnostic measurements
        to enable early intervention and preventive care in high-risk populations.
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