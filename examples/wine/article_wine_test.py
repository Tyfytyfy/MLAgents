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
    print("=== WINE QUALITY DATASET ANALYSIS WITH SOLUTION TRACKING ===")

    wine_qt = pd.read_csv('winequality-red.csv')
    print("Dataset preview:")
    print(wine_qt.head())
    print(f"Dataset shape: {wine_qt.shape}")
    print()

    workflow = create_ml_workflow()
    csv_string = wine_qt.to_csv(index=False)
    data_summary = create_data_summary_from_string(csv_string)

    initial_state = {
        "data_file_path": "winequality-red.csv",
        "data_summary": data_summary,
        "user_objective": "I want to classify wine quality with accuracy of 85% and 10-fold cross validation",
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
            This dataset contains physicochemical properties of red "Vinho Verde" wine samples from the north of Portugal.
            It comprises 1599 instances representing different wine variants.
            
            Features include:
            - Fixed acidity: most acids involved with wine or fixed or nonvolatile (mostly tartaric acid).
            - Volatile acidity: the amount of acetic acid in wine, which at too high of levels can lead to an unpleasant, vinegar taste.
            - Citric acid: found in small quantities, acts as a preservative and adds 'freshness' and flavor to wines.
            - Residual sugar: the amount of sugar remaining after fermentation stops; rare to find wines with less than 1 gram/liter.
            - Chlorides: the amount of salt in the wine.
            - Free sulfur dioxide: the free form of SO2 exists in equilibrium between molecular SO2 (as a dissolved gas) and bisulfite ion; it prevents microbial growth and oxidation.
            - Total sulfur dioxide: amount of free and bound forms of S02; in low concentrations, SO2 is mostly undetectable in wine, but at free SO2 concentrations over 50 ppm, SO2 becomes evident in the nose and taste of wine.
            - Density: the density of water is close to that of water depending on the percent alcohol and sugar content.
            - pH: describes how acidic or basic a wine is on a scale from 0 (very acidic) to 14 (very basic); most wines are between 3-4 on the pH scale.
            - Sulphates: a wine additive which can contribute to sulfur dioxide gas (S02) levels, which acts as an antimicrobial and antioxidant.
            - Alcohol: the percent alcohol content of the wine.
        
            Target variable:
            - Quality: a sensory score between 0 and 10 given by wine experts.
        
            Goal: predict the quality score based on the chemical composition of the wine.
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