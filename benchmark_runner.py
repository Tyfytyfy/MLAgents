import os
import sys
import importlib.util
from pathlib import Path
from datetime import datetime
import traceback
from tqdm import tqdm
import json

from benchmark.git_tracker import GitTracker
from benchmark.results_writer import BenchmarkResultsWriter


def find_example_directories(examples_path="examples"):
    examples_dir = Path(examples_path)
    test_dirs = []

    for item in examples_dir.iterdir():
        if item.is_dir():
            config_file = item / "config.yaml"
            run_file = item / "run.py"

            if config_file.exists() and run_file.exists():
                test_dirs.append(item)
                print(f"Found test: {item.name}")
            else:
                print(f"Skipping {item.name} (missing config.yaml or run.py)")

    return test_dirs


def run_single_test(test_dir):
    test_name = test_dir.name
    run_file = test_dir / "run.py"

    try:
        spec = importlib.util.spec_from_file_location(f"run_{test_name}", run_file)
        module = importlib.util.module_from_spec(spec)

        sys.path.insert(0, str(test_dir))

        spec.loader.exec_module(module)

        print(f"\n{'=' * 60}")
        print(f"Running: {test_name}")
        print(f"{'=' * 60}")

        result = module.run_test()

        sys.path.remove(str(test_dir))

        return {
            "status": "success",
            "test_name": test_name,
            "result": result
        }

    except Exception as e:
        print(f"\nERROR in {test_name}:")
        print(traceback.format_exc())

        if str(test_dir) in sys.path:
            sys.path.remove(str(test_dir))

        return {
            "status": "error",
            "test_name": test_name,
            "error": str(e),
            "traceback": traceback.format_exc()
        }


def extract_metrics_from_result(result):
    if result["status"] == "error":
        return None

    final_state = result["result"]["final_state"]
    config = result["result"]["config"]
    reference_metrics = result["result"].get("reference_metrics", {})

    model_metrics = {}
    execution_status = "unknown"
    successful_iterations = 0

    messages = final_state.get("messages", [])

    for message in messages:
        if hasattr(message, 'additional_kwargs') and message.additional_kwargs.get("type") == "code_execution":
            if message.additional_kwargs.get("execution_status") == "success":
                successful_iterations += 1
        elif isinstance(message, dict) and message.get("type") == "code_execution":
            if message.get("execution_status") == "success":
                successful_iterations += 1

    for message in reversed(messages):
        if hasattr(message, 'additional_kwargs') and message.additional_kwargs.get("type") == "code_execution":
            if message.additional_kwargs.get("execution_status") == "success":
                model_metrics = message.additional_kwargs.get("model_metrics", {})
                execution_status = message.additional_kwargs.get("execution_status", "unknown")
                break
        elif isinstance(message, dict) and message.get("type") == "code_execution":
            if message.get("execution_status") == "success":
                model_metrics = message.get("model_metrics", {})
                execution_status = message.get("execution_status", "unknown")
                break

    data_file_path = final_state.get("data_file_path", "")
    dataset_name = os.path.basename(data_file_path).replace(".csv", "")

    primary_metric = None
    target_value = None

    target_analysis = final_state.get("target_analysis", {})
    if isinstance(target_analysis, dict):
        primary_metric = target_analysis.get("primary_metric")
        target_value = target_analysis.get("target_value")

    final_status = execution_status
    iteration_count = final_state.get("iteration_count", 0)
    max_iterations = final_state.get("max_iterations", 15)

    if execution_status == "success":
        if primary_metric and target_value:
            achieved_value = model_metrics.get(primary_metric, 0)
            if achieved_value != "N/A":
                try:
                    if float(achieved_value) < float(target_value):
                        final_status = "failed"
                except:
                    pass

        if iteration_count >= max_iterations:
            if final_status != "failed":
                final_status = "failed"

    metrics = {
        "dataset": config["dataset_name"],
        "objective": config["objective"],
        "iterations": successful_iterations,
        "execution_time": str(final_state.get("execution_time", "N/A")),
        "total_tokens": final_state.get("total_tokens", 0),
        "status": final_status,
        "_dataset_folder_name": dataset_name,
        "_reference_metrics": reference_metrics
    }

    metrics.update(model_metrics)

    return metrics


def load_iteration_metrics(dataset_name):
    solutions_dir = Path("benchmark_solutions") / dataset_name

    print(f"Loading iterations for {dataset_name} from {solutions_dir}")

    if not solutions_dir.exists():
        print(f"  Directory does not exist: {solutions_dir}")
        return []

    iterations = []
    metrics_files = list(solutions_dir.glob("metrics_iteration_*.json"))

    metrics_files.sort(key=lambda x: int(x.stem.split('_')[-1]))

    print(f"  Found {len(metrics_files)} metric files")

    for metrics_file in metrics_files:
        try:
            with open(metrics_file, 'r') as f:
                iteration_data = json.load(f)
                iterations.append(iteration_data)
                print(f"  Loaded: {metrics_file.name}")
        except Exception as e:
            print(f"  Warning: Could not load {metrics_file}: {e}")

    return iterations


def main():
    print("=" * 60)
    print("ML WORKFLOW BENCHMARK RUNNER")
    print("=" * 60)

    test_dirs = find_example_directories("benchmark_examples")

    if not test_dirs:
        print("\nNo tests found in benchmark_examples/ directory")
        return

    print(f"\nFound {len(test_dirs)} tests to run\n")

    results_dir = Path("benchmark/results")
    results_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    excel_path = results_dir / f"benchmark_results_{timestamp}.xlsx"

    writer = BenchmarkResultsWriter(excel_path)

    results = []
    for test_dir in tqdm(test_dirs, desc="Running tests"):
        result = run_single_test(test_dir)
        results.append(result)

        metrics = extract_metrics_from_result(result)

        if metrics:
            dataset_folder_name = metrics.pop("_dataset_folder_name")
            writer.add_result(metrics)

            print(f"\n=== Loading iterations for {dataset_folder_name} ===")
            iterations = load_iteration_metrics(dataset_folder_name)
            if iterations:
                writer.add_iteration_data(metrics["dataset"], iterations)
                print(f"Added {len(iterations)} iterations for {metrics['dataset']}")
            else:
                print(f"No iterations found for {dataset_folder_name}")

            dataset_dir = Path("benchmark_solutions") / dataset_folder_name
            GitTracker.commit_test_run(str(dataset_dir), metrics["dataset"], metrics)

        else:
            dataset_name = result.get("test_name", "unknown")
            writer.add_result({
                "dataset": dataset_name,
                "objective": "N/A",
                "status": "ERROR",
                "error": result.get("error", "Unknown error")
            })

    writer.save()

    print("\n" + "=" * 60)
    print("BENCHMARK COMPLETED")
    print("=" * 60)
    print(f"Tests run: {len(results)}")
    print(f"Successful: {sum(1 for r in results if r['status'] == 'success')}")
    print(f"Failed: {sum(1 for r in results if r['status'] == 'error')}")
    print(f"\nResults saved to: {excel_path}")


if __name__ == "__main__":
    main()