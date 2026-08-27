import os
import sys
import json
import traceback
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import yaml
from dotenv import load_dotenv
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from experiments.lib.git_tracker import GitTracker
from experiments.lib.results_writer import BenchmarkResultsWriter
from mlagents.utils.data_utils import create_data_summary_from_string
from mlagents.workflow import create_ml_workflow

load_dotenv()

from mlagents.paths import AGENT_SOLUTIONS_DIR, AGENT_TABLES_DIR, SUITE_MGR26

EXAMPLES_DIR = SUITE_MGR26
RESULTS_DIR = AGENT_TABLES_DIR
SOLUTIONS_DIR = AGENT_SOLUTIONS_DIR


def find_configs(examples_path: Path, only: list[str] = None) -> list[dict]:
    if not examples_path.exists():
        raise FileNotFoundError(f"Directory not found: {examples_path.resolve()}")

    configs = []
    for item in sorted(examples_path.iterdir()):
        if not item.is_dir():
            continue
        config_file = item / "config.yaml"
        if not config_file.exists():
            print(f"  Skipping {item.name}/ — no config.yaml")
            continue
        if only and item.name not in only:
            continue

        with open(config_file) as f:
            cfg = yaml.safe_load(f)

        cfg["_dir"] = item
        cfg["_name"] = item.name
        raw_path = Path(cfg["dataset_path"])
        cfg["_dataset_path"] = raw_path if raw_path.is_absolute() else item / raw_path
        configs.append(cfg)
        print(f"  Found: {item.name}")

    if only:
        found = {c["_name"] for c in configs}
        missing = [n for n in only if n not in found]
        if missing:
            raise ValueError(f"No config for: {missing}")

    return configs


def build_initial_state(cfg: dict) -> dict:
    dataset_path = cfg["_dataset_path"]
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    df = pd.read_csv(dataset_path)
    print(f"  Shape: {df.shape}")
    data_summary = create_data_summary_from_string(df.to_csv(index=False))

    return {
        "dataset_name": cfg["dataset_name"],
        "data_file_path": str(dataset_path),
        "data_summary": data_summary,
        "user_objective": cfg["objective"],
        "dataset_description": cfg.get("dataset_description", ""),
        "iteration_count": 0,
        "max_iterations": cfg["max_iterations"],
        "debug_count": 0,
        "messages": [],
        "improvement_history": [],
        "data_analysis": {},
        "target_analysis": {},
        "optimization_config": {},
        "feature_engineering": {},
        "solution_history": [],
        "current_best_solution": None,
        "change_focus": None,
        "execution_time": timedelta(0),
        "total_tokens": 0,
        "feature_importance": {},
        "validation_questions": {},
        "research_results": [],
        "search_validation_results": {},
        "max_debug_attempts": cfg.get("max_debug_attempts", 3),
        "solutions_base_dir": str(SOLUTIONS_DIR),
    }


def run_single(cfg: dict, resume: bool = False) -> dict:
    name = cfg["_name"]

    print(f"\n{'='*60}")
    print(f"  Dataset  : {cfg['dataset_name']}")
    print(f"  Objective: {cfg['objective']}")
    print(f"  Max iters: {cfg['max_iterations']}")
    print(f"{'='*60}")

    try:
        initial_state = build_initial_state(cfg)
        workflow = create_ml_workflow()
        final_state = workflow.invoke(initial_state, {"recursion_limit": 150})

        return {
            "status": "success",
            "test_name": name,
            "result": {
                "config": _strip_meta(cfg),
                "final_state": final_state,
                "dataset_name": cfg["dataset_name"],
                "reference_metrics": cfg.get("reference_metrics") or {},
            }
        }

    except Exception as e:
        print(f"\n  ERROR in {name}: {e}")
        print(traceback.format_exc())
        return {
            "status": "error",
            "test_name": name,
            "error": str(e),
            "traceback": traceback.format_exc(),
        }


def _strip_meta(cfg: dict) -> dict:
    return {k: str(v) if isinstance(v, Path) else v
            for k, v in cfg.items() if not k.startswith("_")}


def _msg_data(msg) -> dict | None:
    if hasattr(msg, "additional_kwargs"):
        return msg.additional_kwargs
    if isinstance(msg, dict):
        return msg
    return None


def extract_metrics(run_result: dict) -> dict | None:
    if run_result["status"] == "error":
        return None

    final_state = run_result["result"]["final_state"]
    config = run_result["result"]["config"]
    reference_metrics = run_result["result"].get("reference_metrics") or {}
    messages = final_state.get("messages", [])

    model_metrics = {}
    execution_status = "unknown"
    successful_iterations = 0

    for msg in messages:
        data = _msg_data(msg)
        if data and data.get("type") == "code_execution":
            if data.get("execution_status") == "success":
                successful_iterations += 1

    for msg in reversed(messages):
        data = _msg_data(msg)
        if data and data.get("type") == "code_execution":
            if data.get("execution_status") == "success":
                model_metrics = data.get("model_metrics", {})
                execution_status = "success"
                break

    opt_config = final_state.get("optimization_config") or {}
    primary_metric = opt_config.get("primary_metric")
    target_value = opt_config.get("target_value")
    metric_direction = opt_config.get("metric_direction", "maximize")

    data_file_path = final_state.get("data_file_path", "")
    _basename = os.path.basename(data_file_path).replace(".csv", "")
    # data_file_path may point to a temp 'data.csv' — fall back to config dataset_name
    dataset_folder_name = _basename if _basename != "data" else config.get("dataset_name", _basename)

    if execution_status == "unknown":
        final_status = "failed"
    else:
        final_status = execution_status

    if execution_status == "success" and primary_metric and target_value is not None:
        try:
            achieved = float(model_metrics.get(primary_metric, 0))
            target = float(target_value)
            # Normalize to [0,1] — metrics may come as percentages (e.g. 85 instead of 0.85)
            if achieved > 1.0:
                achieved = achieved / 100.0
            if target > 1.0:
                target = target / 100.0
            if metric_direction == "maximize" and achieved < target:
                final_status = "target_not_met"
            elif metric_direction == "minimize" and achieved > target:
                final_status = "target_not_met"
        except (TypeError, ValueError):
            pass

    best = final_state.get("current_best_solution") or {}
    best_metrics = best.get("model_metrics", model_metrics)

    metrics = {
        "dataset": config["dataset_name"],
        "objective": config["objective"],
        "successful_executions": successful_iterations,
        "iterations": final_state.get("iteration_count", 0),
        "execution_time": str(final_state.get("execution_time", "N/A")),
        "total_tokens": final_state.get("total_tokens", 0),
        "status": final_status,
        "primary_metric": primary_metric,
        "target_value": target_value,
        "_dataset_folder_name": dataset_folder_name,
        "_reference_metrics": reference_metrics,
    }

    metrics.update(best_metrics)
    return metrics


def load_iteration_metrics(dataset_folder_name: str) -> list:
    solutions_dir = SOLUTIONS_DIR / dataset_folder_name
    if not solutions_dir.exists():
        return []

    files = sorted(
        solutions_dir.glob("metrics_iteration_*.json"),
        key=lambda x: int(x.stem.split("_")[-1])
    )

    iterations = []
    for f in files:
        try:
            with open(f) as fh:
                iterations.append(json.load(fh))
        except Exception as e:
            print(f"  Warning: could not load {f.name}: {e}")

    print(f"  Loaded {len(iterations)} iteration files for {dataset_folder_name}")
    return iterations


def load_best_metrics_from_solutions(solution_dir: Path, cfg: dict) -> dict | None:
    """Load the best metrics from saved JSON files in a solution directory."""
    if not solution_dir.exists():
        return None

    files = sorted(
        solution_dir.glob("metrics_iteration_*.json"),
        key=lambda x: int(x.stem.split("_")[-1])
    )
    if not files:
        return None

    best_metrics = {}
    best_accuracy = -1
    total_iterations = len(files)
    successful_iterations = 0

    for f in files:
        try:
            with open(f) as fh:
                data = json.load(fh)
            if data.get("status") == "success":
                successful_iterations += 1
                m = data.get("metrics", {})
                acc = m.get("accuracy", 0)
                if acc > best_accuracy:
                    best_accuracy = acc
                    best_metrics = {k: v for k, v in m.items() if k != "folds"}
        except Exception:
            pass

    if not best_metrics:
        return None

    reference_metrics = cfg.get("reference_metrics") or {}

    metrics = {
        "dataset": cfg["dataset_name"],
        "objective": cfg.get("objective", "N/A"),
        "successful_executions": successful_iterations,
        "iterations": total_iterations,
        "execution_time": "N/A",
        "total_tokens": 0,
        "status": "success",
        "primary_metric": None,
        "target_value": None,
        "_dataset_folder_name": solution_dir.name,
        "_reference_metrics": reference_metrics,
    }
    metrics.update(best_metrics)
    return metrics


def main():
    only = [
        "optdigits_ldr", "page-blocks_ldr", "pendigits_ldr", "phoneme_ldr",
        "satimage_ldr", "segment_ldr", "spambase_ldr", "tic-tac-toe_ldr",
        "vehicle_ldr", "wdbc_ldr", "wine", "wine-quality_ldr",
        "breast_cancer", "diabetes_small",
    ]
    excel_from_all = True  # Generate excel from ALL solutions, not just this run
    resume = False

    print("=" * 60)
    print("ML WORKFLOW BENCHMARK RUNNER")
    print("=" * 60)

    configs = find_configs(EXAMPLES_DIR, only=only)

    if not configs:
        print(f"\nNo configs found in {EXAMPLES_DIR}/")
        return

    print(f"\nRunning {len(configs)} dataset(s)\n")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    excel_path = RESULTS_DIR / f"benchmark_results_{timestamp}.xlsx"
    writer = BenchmarkResultsWriter(excel_path)

    run_results = []
    ran_dataset_folders = set()

    for cfg in tqdm(configs, desc="Benchmarking"):
        run_result = run_single(cfg, resume=resume)
        run_results.append(run_result)

        metrics = extract_metrics(run_result)

        if metrics:
            dataset_folder_name = metrics.pop("_dataset_folder_name")
            ran_dataset_folders.add(dataset_folder_name)
            writer.add_result(metrics)

            iterations = load_iteration_metrics(dataset_folder_name)
            if iterations:
                writer.add_iteration_data(metrics["dataset"], iterations)

            dataset_dir = SOLUTIONS_DIR / dataset_folder_name
            dataset_dir.mkdir(parents=True, exist_ok=True)
            GitTracker.commit_test_run(str(dataset_dir), metrics["dataset"], metrics)

        else:
            ran_dataset_folders.add(run_result.get("test_name", "unknown"))
            writer.add_result({
                "dataset": run_result.get("test_name", "unknown"),
                "objective": "N/A",
                "status": "ERROR",
                "error": run_result.get("error", "Unknown error"),
            })

    # Load results from ALL solution dirs not run this session
    if excel_from_all and SOLUTIONS_DIR.exists():
        print(f"\n--- Loading existing results from {SOLUTIONS_DIR} ---")
        all_configs = find_configs(EXAMPLES_DIR, only=None)
        config_by_name = {c["_name"]: c for c in all_configs}

        for sol_dir in sorted(SOLUTIONS_DIR.iterdir()):
            if not sol_dir.is_dir() or sol_dir.name in ran_dataset_folders:
                continue

            cfg = config_by_name.get(sol_dir.name)
            if not cfg:
                for c in all_configs:
                    ds_path = c.get("_dataset_path", Path())
                    if ds_path.stem == sol_dir.name:
                        cfg = c
                        break

            if not cfg:
                print(f"  Skipping {sol_dir.name} — no matching config")
                continue

            metrics = load_best_metrics_from_solutions(sol_dir, cfg)
            if metrics:
                dataset_folder_name = metrics.pop("_dataset_folder_name")
                print(f"  Loaded: {metrics['dataset']} from {sol_dir.name}")
                writer.add_result(metrics)

                iterations = load_iteration_metrics(dataset_folder_name)
                if iterations:
                    writer.add_iteration_data(metrics["dataset"], iterations)
            else:
                print(f"  Skipping {sol_dir.name} — no successful metrics")

    writer.save()

    succeeded = sum(1 for r in run_results if r["status"] == "success")
    failed = sum(1 for r in run_results if r["status"] == "error")

    print(f"\n{'='*60}")
    print(f"BENCHMARK COMPLETE")
    print(f"{'='*60}")
    print(f"  Total   : {len(run_results)}")
    print(f"  Success : {succeeded}")
    print(f"  Error   : {failed}")
    print(f"  Results : {excel_path}")


if __name__ == "__main__":
    main()