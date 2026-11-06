"""Węzeł grafu uruchamiający sondę portfelową — przed pętlą poprawy.

To nie jest agent: nie podejmuje decyzji i nie wywołuje modelu językowego. Mierzy
ustalony zestaw pipeline'ów i zapisuje ranking do stanu, żeby LLM zaczynał od danych
zamiast od priora. Wyłączany flagą `enable_portfolio`.
"""

import time

from mlagents.codegen.evaluation_template import N_SPLITS, N_SPLITS_INNER, PROTOCOL_622, RANDOM_SEED
from mlagents.probe.portfolio import (format_for_prompt, reconcile_recommendations,
                                      run_portfolio)


def portfolio_probe_node(state) -> dict:
    if not state.get("enable_portfolio", True):
        return {"portfolio_results": []}

    csv_path = state.get("data_file_path")
    if not csv_path:
        return {"portfolio_results": []}

    target = (state.get("target_analysis") or {}).get("target_variable")
    started = time.time()
    print("=== SONDA PORTFELOWA ===")
    try:
        holdout = state.get("protocol") == PROTOCOL_622
        split_seed = state.get("split_seed")
        results = run_portfolio(csv_path, target,
                                with_scalers=state.get("portfolio_with_scalers", False),
                                n_splits=N_SPLITS_INNER if holdout else N_SPLITS,
                                split_seed=None if not holdout else
                                (RANDOM_SEED if split_seed is None else int(split_seed)))
    except Exception as exc:
        print(f"SONDA: pominięta — {type(exc).__name__}: {exc}")
        return {"portfolio_results": []}

    for i, r in enumerate(results, 1):
        print(f"  {i}. {r['model']:32} + {r['scaler']:16} {r['accuracy']:.4f} "
              f"(+/-{r['std']:.4f})  {r['seconds']}s")
    print(f"=== SONDA: {len(results)} pipeline'ów w {time.time()-started:.0f}s, "
          f"0 wywołań API ===")
    # Rekomendacje algorytmów pochodzą z heurystyk `target_agent`, wyliczonych ZANIM
    # cokolwiek zmierzono. Zostawienie ich obok rankingu sondy stawia w prompcie dwie
    # sprzeczne informacje — i wygrywa ta, która jest częścią analizy zadania.
    target_analysis = dict(state.get("target_analysis") or {})
    before = [a.get("name") for a in (target_analysis.get("recommended_algorithms") or [])
              if isinstance(a, dict)]
    target_analysis["recommended_algorithms"] = reconcile_recommendations(
        results, target_analysis.get("recommended_algorithms"))
    after = [a["name"] for a in target_analysis["recommended_algorithms"]]
    if before:
        print(f"  rekomendacje przed sondą: {', '.join(before)}")
        print(f"  po uzgodnieniu z pomiarem: {', '.join(after[:4])}...")

    return {"portfolio_results": results,
            "portfolio_summary": format_for_prompt(results),
            "target_analysis": target_analysis,
            "heuristic_algorithms": before}
