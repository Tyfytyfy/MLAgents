"""Węzeł grafu uruchamiający sondę portfelową — przed pętlą poprawy.

To nie jest agent: nie podejmuje decyzji i nie wywołuje modelu językowego. Mierzy
ustalony zestaw pipeline'ów i zapisuje ranking do stanu, żeby LLM zaczynał od danych
zamiast od priora. Wyłączany flagą `enable_portfolio`.
"""

import time

from mlagents.probe.portfolio import format_for_prompt, run_portfolio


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
        results = run_portfolio(csv_path, target,
                                with_scalers=state.get("portfolio_with_scalers", False))
    except Exception as exc:
        print(f"SONDA: pominięta — {type(exc).__name__}: {exc}")
        return {"portfolio_results": []}

    for i, r in enumerate(results, 1):
        print(f"  {i}. {r['model']:32} + {r['scaler']:16} {r['accuracy']:.4f} "
              f"(+/-{r['std']:.4f})  {r['seconds']}s")
    print(f"=== SONDA: {len(results)} pipeline'ów w {time.time()-started:.0f}s, "
          f"0 wywołań API ===")
    return {"portfolio_results": results,
            "portfolio_summary": format_for_prompt(results)}
