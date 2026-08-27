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