import pandas as pd
from sklearn.datasets import load_iris
from io import StringIO
from dotenv import load_dotenv

from workflow import create_ml_workflow, get_analysis_results, get_execution_results, get_validation_results

load_dotenv()


def load_iris_as_csv():
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df['species'] = iris.target_names[iris.target]

    csv_buffer = StringIO()
    df.to_csv(csv_buffer, index=False)
    return csv_buffer.getvalue()


def main():
    print("=== IRIS DATASET ANALYSIS ===")

    iris_csv = load_iris_as_csv()

    lines = iris_csv.split('\n')[:6]
    print("Dataset preview:")
    for line in lines:
        if line.strip():
            print(line)
    print("...")
    print(f"Total lines: {len(iris_csv.split('\n')) - 1}")
    print()

    workflow = create_ml_workflow()

    initial_state = {
        "data": iris_csv,
        "user_objective":
        """
        I want to classify iris flowers into species based on measurements.
        Requirements:
        - Minimum accuracy: 90%
        - Model should be explainable (no black box)
        """,
        "messages": [],
        "data_analysis": {},
        "target_analysis": {},
        "feature_engineering": {}
    }

    print("Running ML workflow analysis...")
    result = workflow.invoke(initial_state)

    analysis = get_analysis_results(result)

    print("\n=== ANALYSIS RESULTS ===")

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

    execution = get_execution_results(result)
    print(f"Execution Status: {execution['execution_status']}")
    print(f"Model Metrics: {execution['model_metrics']}")
    print(f"Logs: {execution['execution_logs']}")

    validation = get_validation_results(result)
    print(f"Validation Status: {validation['validation_status']}")
    print(f"Requirements Met: {validation['requirements_met']}")
    print(f"Assessment: {validation['model_assessment']}")
    print(f"Suggestions: {validation['improvement_suggestions']}")

    return result


if __name__ == "__main__":
    main()