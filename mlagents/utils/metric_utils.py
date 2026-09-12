def get_best_value_from_history(solution_history, metric_direction="maximize"):
    if not solution_history:
        return 0

    values = [s.get("accuracy", 0) for s in solution_history]

    if not values:
        return 0

    if metric_direction == "maximize":
        return max(values)
    else:
        return min(values)


def get_previous_value_from_history(solution_history):
    if len(solution_history) < 2:
        return 0

    return solution_history[-2].get("accuracy", 0)

# Kanoniczne nazwy metryk - te same, ktore produkuje parser wyjscia
# (code_execution_agent._normalize_metric_key). Dotad target_agent byl instruowany,
# zeby pisac "roc auc" ze spacja, a parser tworzyl klucz "roc_auc" z podkresleniem.
# metrics.get("roc auc") zwracal None i kod siegal awaryjnie po accuracy - co przez
# przypadek ratowalo pomiar w 13 przebiegach, w ktorych model wybral roc auc.
CANONICAL_METRICS = {
    "accuracy": "accuracy",
    "roc auc": "roc_auc", "roc_auc": "roc_auc", "auc": "roc_auc", "auc roc": "roc_auc",
    "auc-roc": "roc_auc", "roc-auc": "roc_auc", "rocauc": "roc_auc",
    "f1": "f1_score", "f1 score": "f1_score", "f1_score": "f1_score", "f1-score": "f1_score",
    "precision": "precision", "recall": "recall",
    "mse": "mse", "mae": "mae", "r2": "r2_score", "r2 score": "r2_score", "r2_score": "r2_score",
    "r-squared": "r2_score",
}


def canonical_metric_name(name) -> str:
    """Nazwa metryki w postaci, pod ktora parser zapisuje ja w model_metrics."""
    key = str(name or "accuracy").strip().lower()
    return CANONICAL_METRICS.get(key, key.replace(" ", "_").replace("-", "_"))
