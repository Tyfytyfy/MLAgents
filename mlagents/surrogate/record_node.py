"""Zapis wyniku iteracji — bez modelu językowego.

Zastępuje `validation_agent` w ramieniu surogatowym. Tamten wywołuje `gpt-4o`, żeby
wygenerować ZDANIE oceniające ("the current solution improved over the best"), a potem
wykonuje księgowanie: dopisuje migawkę do historii i porównuje wynik z rekordem.

Surogat czyta stamtąd wyłącznie liczbę — `solution_history[-1]["accuracy"]`. Zdanie nie
jest czytane przez nic. Przy budżecie 30 iteracji to trzydzieści wywołań modelu na
przebieg za tekst, którego nikt nie używa.

Ten węzeł zachowuje CAŁE księgowanie i pomija narrację. Porównanie `current > best` to
arytmetyka, nie ocena.
"""

import time
from datetime import datetime

from mlagents.state import SolutionSnapshot


def _message_data(msg) -> dict | None:
    """Tresc wiadomosci niezaleznie od tego, czy to obiekt LangChain czy slownik.
    Lokalnie, zeby pakiet surogata nie zalezal od modulow agentow."""
    if hasattr(msg, "additional_kwargs"):
        return msg.additional_kwargs or None
    return msg if isinstance(msg, dict) else None


def record_result_node(state) -> dict:
    started = time.time()
    messages = state.get("messages", [])

    execution, generated_code = None, ""
    for msg in reversed(messages):
        d = _message_data(msg)
        if not d:
            continue
        if execution is None and d.get("type") == "code_execution":
            execution = d
        if not generated_code and d.get("type") == "code_generation":
            generated_code = d.get("generated_code", "")
        if execution is not None and generated_code:
            break

    if execution is None or execution.get("execution_status") != "success":
        print("=== ZAPIS: wykonanie nieudane, historia bez zmian ===")
        return {"last_execution_ok": False, "execution_time": state.get("execution_time")}

    metrics = execution.get("model_metrics") or {}
    config = state.get("optimization_config") or {}
    primary = config.get("primary_metric") or "accuracy"
    direction = config.get("metric_direction") or "maximize"
    value = metrics.get(primary, metrics.get("accuracy"))
    if not isinstance(value, (int, float)):
        print(f"=== ZAPIS: brak metryki '{primary}', historia bez zmian ===")
        return {"last_execution_ok": False, "execution_time": state.get("execution_time")}

    snapshot = SolutionSnapshot(
        iteration=state.get("iteration_count", 0),
        accuracy=float(value),
        model_metrics=metrics,
        data_analysis=state.get("data_analysis", {}),
        target_analysis=state.get("target_analysis", {}),
        feature_engineering=state.get("feature_engineering", {}),
        generated_code=generated_code,
        status="success",
        timestamp=datetime.now().isoformat(),
    )

    history = list(state.get("solution_history") or []) + [snapshot]
    best = state.get("current_best_solution")
    if not best:
        best, opis = snapshot, "PIERWSZY WYNIK"
    else:
        poprzedni = best.get("accuracy", 0)
        lepszy = value > poprzedni if direction == "maximize" else value < poprzedni
        if lepszy:
            best, opis = snapshot, f"NOWY REKORD (poprzedni {poprzedni:.4f})"
        else:
            opis = f"bez poprawy (rekord {poprzedni:.4f})"

    print(f"=== ZAPIS: {primary}={value:.4f} — {opis}  [{time.time()-started:.3f}s, 0 wywołań LLM] ===")
    return {"solution_history": history, "current_best_solution": best,
            "last_execution_ok": True, "execution_time": state.get("execution_time")}
