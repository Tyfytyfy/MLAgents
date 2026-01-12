import yaml
import pandas as pd
from datetime import timedelta
from pathlib import Path
from dotenv import load_dotenv

from workflow import create_ml_workflow
from utils.data_utils import create_data_summary_from_string

load_dotenv()


def run_test():
    script_dir = Path(__file__).parent

    config_path = script_dir / "config.yaml"
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    dataset_path = script_dir / config['dataset_path']
    df = pd.read_csv(dataset_path)

    print(f"\n=== Running test: {config['dataset_name']} ===")
    print(f"Dataset shape: {df.shape}")
    print(f"Objective: {config['objective']}")

    csv_string = df.to_csv(index=False)
    data_summary = create_data_summary_from_string(csv_string)

    initial_state = {
        "data_file_path": str(dataset_path),
        "data_summary": data_summary,
        "user_objective": config['objective'],
        "iteration_count": 0,
        "max_iterations": config['max_iterations'],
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
        "dataset_description": config['dataset_description']
    }

    workflow = create_ml_workflow()
    result = workflow.invoke(initial_state, {"recursion_limit": 150})

    return {
        "config": config,
        "final_state": result,
        "dataset_name": config['dataset_name'],
        "reference_metrics": config.get('reference_metrics', {})
    }


if __name__ == "__main__":
    result = run_test()
    print(f"\n=== Test completed ===")
    print(f"Final iterations: {result['final_state'].get('iteration_count', 0)}")
    print(f"Execution time: {result['final_state'].get('execution_time', timedelta(0))}")