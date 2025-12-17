import os
import sys
import importlib.util
from pathlib import Path
from datetime import datetime
import traceback
from tqdm import tqdm

from benchmark.results_writer import BenchmarkResultsWriter


def find_example_directories(examples_path="benchmark_examples"):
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

    model_metrics = {}
    execution_status = "unknown"

    messages = final_state.get("messages", [])
    for message in reversed(messages):
        if hasattr(message, 'additional_kwargs') and message.additional_kwargs.get("type") == "code_execution":
            model_metrics = message.additional_kwargs.get("model_metrics", {})
            execution_status = message.additional_kwargs.get("execution_status", "unknown")
            break
        elif isinstance(message, dict) and message.get("type") == "code_execution":
            model_metrics = message.get("model_metrics", {})
            execution_status = message.get("execution_status", "unknown")
            break

    metrics = {
        "dataset": config["dataset_name"],
        "objective": config["objective"],
        "iterations": final_state.get("iteration_count", 0),
        "execution_time": str(final_state.get("execution_time", "N/A")),
        "total_tokens": final_state.get("total_tokens", 0),
        "status": execution_status
    }

    metrics.update(model_metrics)

    return metrics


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
            writer.add_result(metrics)
        else:
            writer.add_result({
                "dataset": result["test_name"],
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