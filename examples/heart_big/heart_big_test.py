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
    print("=== HEART  DATASET ANALYSIS WITH SOLUTION TRACKING ===")

    heart_qt = pd.read_csv('heart_2022_no_nans.csv')
    print("Dataset preview:")
    print(heart_qt.head())
    print(f"Dataset shape: {heart_qt.shape}")
    print()

    workflow = create_ml_workflow()
    csv_string = heart_qt.to_csv(index=False)
    data_summary = create_data_summary_from_string(csv_string)
    print(f"DATA SUMMARY !!!! : {data_summary} !!!! ")

    initial_state = {
        "data_file_path": "heart_2022_no_nans.csv",
        "data_summary": data_summary,
        "user_objective": "I want to classify heart diseases with accuracy of 90%, include recall and auc-roc",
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
            This dataset contains key health indicators and lifestyle information derived from the 2022 CDC Behavioral Risk Factor Surveillance System (BRFSS) survey.
            It comprises over 400,000 instances representing adults from the United States, focused on identifying risk factors for heart disease.
        
            Features include:
            - BMI: Body Mass Index.
            - Smoking: Indicates if the individual has smoked at least 100 cigarettes in their entire life.
            - AlcoholDrinking: Indicates heavy drinkers (adult men having more than 14 drinks per week and adult women having more than 7 drinks per week).
            - Stroke: Indicates if the individual has ever been told they had a stroke.
            - PhysicalHealth: The number of days during the past 30 days that the individual's physical health was not good (illness or injury).
            - MentalHealth: The number of days during the past 30 days that the individual's mental health was not good.
            - DiffWalking: Indicates if the individual has serious difficulty walking or climbing stairs.
            - Sex: The biological sex of the individual (Female or Male).
            - AgeCategory: The age group category of the individual.
            - Race: The race or ethnicity of the individual.
            - Diabetic: Indicates if the individual has ever been told they have diabetes.
            - PhysicalActivity: Indicates if the individual reported doing physical activity or exercise during the past 30 days other than their regular job.
            - GenHealth: Self-reported rating of general health (ranging from Excellent to Poor).
            - SleepTime: The average number of hours of sleep the individual gets in a 24-hour period.
            - Asthma: Indicates if the individual has ever been told they have asthma.
            - KidneyDisease: Indicates if the individual has ever been told they have kidney disease (excluding kidney stones, bladder infection, or incontinence).
            - SkinCancer: Indicates if the individual has ever been told they have skin cancer.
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