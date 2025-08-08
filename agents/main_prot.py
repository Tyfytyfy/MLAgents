import pandas as pd
from sklearn.datasets import load_iris
from io import StringIO
from dotenv import load_dotenv

from workflow import create_data_workflow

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

    workflow = create_data_workflow()

    initial_state = {
        "data": iris_csv,
        "data_profile": "",
        "columns": [],
        "data_types": "",
        "missing_data": ""
    }

    print("Running Data Agent analysis...")
    result = workflow.invoke(initial_state)

    print("\n=== ANALYSIS RESULTS ===")
    print(f"Profile: {result['data_profile']}")
    print(f"Columns: {result['columns']}")
    print(f"Types: {result['data_types']}")
    print(f"Missing: {result['missing_data']}")
    print(f"Target Variable: {result['target_variable']}")
    print(f"Problem Type: {result['problem_type']}")
    print(f"Target Analysis: {result['target_analysis']}")
    print(f"Feature Plan: {result['feature_plan']}")
    print(f"Preprocessing Steps: {result['preprocessing_steps']}")
    print(f"Encoding Method: {result['encoding_method']}")
    print(f"Scaling Method: {result['scaling_method']}")
    print(f"Features to Drop: {result['features_to_drop']}")

    return result


if __name__ == "__main__":
    main()