"""Renderuje specyfikację wybraną przez model zastępczy do kodu — bez LLM-a.

Zastępuje `code_generator_agent` w ramieniu surogatowym. W obecnej architekturze
generator dostawał nazwę strategii i sam decydował, jak ją zrealizować; zgodność
etykiety z faktyczną zmianą wynosiła 22–61%. Tutaj specyfikacja jest jednoznaczna,
więc rozbieżność jest niemożliwa z konstrukcji.

Wywołań API: zero. LLM wraca do gry przy rozszerzaniu przestrzeni (gdy przeszukiwanie
stanie) i przy parametryzacji — to osobne węzły.
"""

import time

from mlagents.agent_utils.code_generator_utils import create_code_generation_message
from mlagents.surrogate.spec import render, validate


def spec_renderer_node(state) -> dict:
    started = time.time()
    spec = state.get("current_spec")
    if not spec:
        return {}

    space = state.get("search_space") or {}
    problems = validate(spec, space) if space else []
    if problems:
        print(f"=== RENDERER: specyfikacja niepoprawna: {problems} ===")

    target = (state.get("target_analysis") or {}).get("target_variable") or "class"
    code = render(spec, target, params=state.get("spec_params"))

    message = create_code_generation_message(
        {"generated_code": code,
         "pipeline_code": f"model = ImbPipeline(...)  # {spec}",
         "model_code": str(spec.get("model"))},
        f"Specyfikacja od modelu zastępczego: "
        f"model={spec.get('model')}, scaler={spec.get('scaler')}, "
        f"selector={spec.get('selector')}, sampler={spec.get('sampler')}")
    print(f"=== RENDERER: kod wygenerowany bez LLM ({time.time()-started:.2f}s) ===")
    return {"messages": [message], "generated_code": code}
