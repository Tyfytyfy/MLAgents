"""Sprawdzenie serwera modelu (zadanie 0.7 z docs/czytaj/15): N wywolan przy kazdej temperaturze.

Kryterium odbioru: wszystkie wywolania bez bledu, z niepusta odpowiedzia, przy podanym
LOCAL_REASONING_EFFORT (serwer musi ten parametr przyjac albo zignorowac, nie odrzucic).

Odmawia, gdy ktorakolwiek rola poszlaby do platnego dostawcy - bez --allow-paid nic nie
wychodzi poza lokalny serwer.

Uzycie (w kontenerze, z OLLAMA_BASE_URL=http://vllm:8000/v1, LLM_PROVIDER=ollama):
    python deploy/llm_check.py --n 100 --temperatures 0 0.7
"""

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mlagents import llm  # noqa: E402

PROMPT = "Write one line of Python that assigns the integer 42 to a variable named x. Code only."


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5, help="wywolan na temperature")
    ap.add_argument("--temperatures", type=float, nargs="+", default=[0.0, 0.7])
    ap.add_argument("--role", default="code_generator_agent")
    ap.add_argument("--allow-paid", action="store_true",
                    help="pozwol na platnego dostawce (domyslnie odmowa)")
    args = ap.parse_args(argv)

    platne = llm.paid_roles()
    if platne and not args.allow_paid:
        print(f"ODMOWA: role {sorted(platne)} poszlyby do platnego dostawcy "
              f"({sorted(set(platne.values()))}). Ustaw LLM_PROVIDER=ollama i usun nadpisania "
              f"LLM_MODEL_<ROLA> albo uzyj --allow-paid swiadomie.")
        return 2

    print(f"model: {llm.describe(args.role)}  base_url: {os.getenv('OLLAMA_BASE_URL')}  "
          f"reasoning_effort: {os.getenv('LOCAL_REASONING_EFFORT', 'none')}")
    bledy = 0
    for t in args.temperatures:
        model = llm.get_llm(args.role, temperature=t)
        czasy, puste = [], 0
        for i in range(args.n):
            t0 = time.time()
            try:
                odp = model.invoke(PROMPT)
            except Exception as e:
                print(f"BLAD   T={t} wywolanie {i + 1}: {type(e).__name__}: {str(e)[:300]}")
                bledy += 1
                continue
            czasy.append(time.time() - t0)
            if not (getattr(odp, "content", "") or "").strip():
                puste += 1
        bledy += puste
        sr = sum(czasy) / len(czasy) if czasy else float("nan")
        print(f"{'OK' if not puste and len(czasy) == args.n else 'BLAD':6} T={t}: "
              f"{len(czasy)}/{args.n} odpowiedzi, puste {puste}, sredni czas {sr:.2f} s")
    return 1 if bledy else 0


if __name__ == "__main__":
    sys.exit(main())
