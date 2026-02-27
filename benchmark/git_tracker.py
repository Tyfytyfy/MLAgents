import subprocess
from pathlib import Path
from datetime import datetime


class GitTracker:

    @staticmethod
    def init_repo_if_needed(dataset_dir):
        dataset_path = Path(dataset_dir)
        git_dir = dataset_path / ".git"

        if not git_dir.exists():
            subprocess.run(["git", "init"], cwd=dataset_dir, check=True)

            gitignore_path = dataset_path / ".gitignore"
            with open(gitignore_path, "w") as f:
                f.write("__pycache__/\n*.pyc\n.DS_Store\n")

            subprocess.run(["git", "add", ".gitignore"], cwd=dataset_dir, check=True)
            subprocess.run(["git", "commit", "-m", "Initial commit"], cwd=dataset_dir, check=True)
            print(f"Git initialized for {dataset_dir}")

    @staticmethod
    def commit_test_run(dataset_dir, dataset_name, metrics):
        dataset_path = Path(dataset_dir)

        GitTracker.init_repo_if_needed(dataset_dir)

        subprocess.run(["git", "add", "."], cwd=dataset_dir, check=True)

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        iterations = metrics.get("iterations", 0)
        status = metrics.get("status", "unknown")

        metric_summary = []
        for key, value in metrics.items():
            if key not in ["dataset", "objective", "status", "iterations", "execution_time", "total_tokens"]:
                if value != "N/A" and isinstance(value, (int, float)):
                    metric_summary.append(f"{key}={value:.3f}")

        metrics_str = ", ".join(metric_summary) if metric_summary else "no metrics"

        commit_msg = f"[{timestamp}] {dataset_name} - {iterations} iterations - {status} - {metrics_str}"

        status = subprocess.run(["git", "status", "--porcelain"], cwd=dataset_dir, capture_output=True, text=True)
        if status.stdout.strip():
            subprocess.run(["git", "commit", "-m", commit_msg], cwd=dataset_dir, check=True)
        else:
            print(f"Nothing to commit for {dataset_name}")
        print(f"Git commit created for {dataset_name}")