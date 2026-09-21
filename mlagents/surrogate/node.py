"""Węzeł sterujący pętlą przez model zastępczy — zamiast bandyty nad strategiami.

Miejsce w grafie to samo co `improvement_agent`: po walidacji, przed generatorem.
Różnica polega na tym, co trafia do generatora. Bandyta podawał NAZWĘ STRATEGII
("dodaj balansowanie klas") i zostawiał LLM-owi decyzję, jak ją zrealizować — co
w zmierzonym przebiegu kończyło się zgodnością etykiety z akcją na poziomie 22–61%.
Tutaj do generatora trafia KONKRETNA SPECYFIKACJA, którą renderuje szablon.

Zmierzone offline na siatce 480 (analysis/surrogate_validation.py, 40 seedów):
z sondą jako planem startowym surogat trafia w optimum siatki w 100% przebiegów
przy budżecie 30 na wszystkich trzech zbiorach. Bez sondy przy budżecie 60: 82/52/85%.
"""

import time

from mlagents.surrogate.model import SurrogateController
from mlagents.surrogate.space import build_space, spec_key


def _short(v):
    return v.rsplit(".", 1)[-1] if isinstance(v, str) else v


def surrogate_node(state) -> dict:
    """Zapisuje wynik ostatniej specyfikacji i wybiera następną."""
    started = time.time()
    iteration = state.get("iteration_count", 0)

    space = state.get("search_space") or build_space(
        extensions=state.get("space_extensions"))
    ctrl = SurrogateController(space, seed=state.get("controller_seed"))
    if state.get("surrogate_state"):
        ctrl.from_dict(state["surrogate_state"])

    # plan startowy z sondy — raz, na początku
    if not ctrl.observations:
        added = ctrl.seed_from_portfolio(state.get("portfolio_results") or [])
        if added:
            print(f"=== SUROGAT: plan startowy z sondy, {added} obserwacji ===")

    # Zapis wyniku poprzedniej iteracji: zmierzone accuracy, bez funkcji nagrody.
    # Gdy wykonanie padlo, historia nie rosnie — bez sprawdzenia `last_execution_ok`
    # surogat przypisalby biezacej specyfikacji wynik z POPRZEDNIEJ iteracji.
    last_spec = state.get("current_spec")
    history = state.get("solution_history") or []
    wykonano = state.get("last_execution_ok")
    if last_spec is not None and wykonano is not None:
        opis = " + ".join(str(_short(last_spec.get(f))) for f in
                          ("model", "scaler", "selector", "sampler", "decision"))
        value = history[-1].get("accuracy") if (wykonano and history) else None
        if isinstance(value, (int, float)):
            ctrl.observe(last_spec, value)
            print(f"=== SUROGAT: zaobserwowano {value:.4f} dla {opis} "
                  f"(obserwacji: {len(ctrl.observations)}) ===")
        else:
            ctrl.observe(last_spec, None)      # niewykonalna na tym zbiorze
            print(f"=== SUROGAT: {opis} niewykonalna, oznaczona "
                  f"(odrzuconych: {len(ctrl.failed)}) ===")

    spec, info = ctrl.select()
    print(f"=== SUROGAT wybiera (iteracja {iteration}) ===")
    for f in ("scaler", "selector", "sampler", "model"):
        print(f"    {f:10} {_short(spec.get(f))}")
    if "predicted" in info:
        print(f"    przewidywanie {info['predicted']:.4f}  niepewność {info['uncertainty']:.4f}  "
              f"obserwacji {info['n_observations']}  pozostało {info['n_remaining']}")
    else:
        print(f"    {info.get('reason')}")

    snap = ctrl.snapshot()
    stagnation = state.get("surrogate_stagnation", 0)
    best_before = state.get("surrogate_best")
    if best_before is not None and snap["best"] is not None and snap["best"] <= best_before:
        stagnation += 1
    else:
        stagnation = 0

    return {
        "current_spec": spec,
        "surrogate_state": ctrl.to_dict(),
        "surrogate_info": info,
        "surrogate_best": snap["best"],
        "surrogate_stagnation": stagnation,
        "search_space": space,
        "iteration_count": iteration + 1,
        "execution_time": state.get("execution_time"),
        "change_focus": "SURROGATE_SPEC",
        # W tej sciezce nie ma debuggera — analiza bledu przez LLM bylaby praca na marne.
        "analyze_errors": False,
        "_surrogate_duration": time.time() - started,
    }
