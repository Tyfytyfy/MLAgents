from datetime import timedelta

import pandas as pd
from dotenv import load_dotenv

from utils.print_details import display_data_analysis_results, display_solution_tracking_details, \
    display_target_analysis_results, display_improvement_details, display_feature_engineering_results, \
    display_validation_results, display_explanation_results
from workflow import create_ml_workflow, get_analysis_results, get_validation_results, get_explanation_results, \
    get_improvement_results
from utils.data_utils import create_data_summary_from_string

load_dotenv()


def main():
    print("=== BREAST CANCER DATASET ANALYSIS WITH SOLUTION TRACKING ===")

    data = pd.read_csv('data.csv')
    print("Dataset preview:")
    print(data.head())
    print(f"Dataset shape: {data.shape}")
    print()

    workflow = create_ml_workflow()
    csv_string = data.to_csv(index=False)
    data_summary = create_data_summary_from_string(csv_string)

    initial_state = {
        "data_file_path": "data.csv",
        "data_summary": data_summary,
        "user_objective": "I want to classify breast cancers with accuracy of 80%",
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
    This is a breast cancer diagnostic dataset from clinical pathology.
    Contains patient records with tumor cell measurements obtained from digitized images of fine needle aspirate (FNA) of breast masses.

    Features describe characteristics of cell nuclei present in the images:
    - Radius: mean distance from center to perimeter points
    - Texture: standard deviation of gray-scale values
    - Perimeter: perimeter of the nucleus
    - Area: area of the nucleus
    - Smoothness: local variation in radius lengths
    - Compactness: perimeter^2 / area - 1.0
    - Concavity: severity of concave portions of the contour
    - Concave points: number of concave portions of the contour
    - Symmetry: symmetry of the nucleus
    - Fractal dimension: coastline approximation - 1

    Each feature has mean, standard error (SE), and worst (largest) values computed.

    Goal: classify tumors as malignant or benign based on cell nucleus characteristics.
    """
    }

    print("Running ML workflow analysis with solution tracking...")
    result = workflow.invoke(initial_state)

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
