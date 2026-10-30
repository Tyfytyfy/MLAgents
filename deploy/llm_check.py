"""Sprawdzenie serwera modelu (zadanie 0.7 z docs/czytaj/15): N wywolan przy kazdej temperaturze.

Kryterium odbioru: wszystkie wywolania bez bledu, z niepusta odpowiedzia, przy podanym
LOCAL_REASONING_EFFORT (serwer musi ten parametr przyjac albo zignorowac, nie odrzucic).

Odmawia, gdy ktorakolwiek rola poszlaby do platnego dostawcy - bez --allow-paid nic nie
wychodzi poza lokalny serwer.

Dwie rzeczy dopisane pod llama.cpp na V100 (relacja prz_learning, 30.10.2026):
- **Rozgrzanie.** Pierwsze zapytanie po starcie bylo 10-20x wolniejsze (kompilacja kerneli
  na Volcie), a wlasny --warmup serwera nie wystarcza. --warmup K wysyla K zapytan w ksztalcie
  generacji kodu, ktore nie wchodza do pomiaru.
- **Powtarzalnosc.** Przy kilku slotach (--parallel) serwer laczy zapytania w paczki, wiec
  T = 0 nie musi dawac identycznych odpowiedzi. Typ kanalu F0 (dok. 14 §8) opiera sie na tym,
  ze przy T = 0 powtorzenie daje ten sam kod, wiec liczymy rozne odpowiedzi przy kazdej
  temperaturze. --require-deterministic robi z tego blad przy T = 0.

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
# Ksztalt zblizony do generacji kodu w petli: kilkadziesiat linii Pythona na wyjsciu.
CODE_PROMPT = ("Write a complete Python script that loads 'data.csv' with pandas, splits off the "
               "column 'target', builds a scikit-learn Pipeline with StandardScaler and "
               "RandomForestClassifier(random_state=0), evaluates it with 5-fold stratified "
               "cross-validation and prints the mean accuracy. Code only, no explanations.")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5, help="wywolan na temperature")
    ap.add_argument("--temperatures", type=float, nargs="+", default=[0.0, 0.7])
    ap.add_argument("--role", default="code_generator_agent")
    ap.add_argument("--warmup", type=int, default=0, help="zapytan rozgrzewajacych poza pomiarem")
    ap.add_argument("--code-prompt", action="store_true",
                    help="pytaj promptem generacji kodu (dluzsza odpowiedz, realna powtarzalnosc)")
    ap.add_argument("--require-deterministic", action="store_true",
                    help="blad, gdy przy T = 0 odpowiedzi sie roznia")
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
    prompt = CODE_PROMPT if args.code_prompt else PROMPT
    bledy = 0
    if args.warmup:
        model = llm.get_llm(args.role, temperature=0.0)
        for i in range(args.warmup):
            t0 = time.time()
            try:
                model.invoke(CODE_PROMPT)
                print(f"rozgrzanie {i + 1}/{args.warmup}: {time.time() - t0:.1f} s")
            except Exception as e:
                print(f"BLAD   rozgrzanie {i + 1}: {type(e).__name__}: {str(e)[:300]}")
                bledy += 1
    for t in args.temperatures:
        model = llm.get_llm(args.role, temperature=t)
        czasy, puste, tresci = [], 0, []
        for i in range(args.n):
            t0 = time.time()
            try:
                odp = model.invoke(prompt)
            except Exception as e:
                print(f"BLAD   T={t} wywolanie {i + 1}: {type(e).__name__}: {str(e)[:300]}")
                bledy += 1
                continue
            czasy.append(time.time() - t0)
            tresc = (getattr(odp, "content", "") or "").strip()
            tresci.append(tresc)
            if not tresc:
                puste += 1
        bledy += puste
        sr = sum(czasy) / len(czasy) if czasy else float("nan")
        rozne = len(set(tresci))
        print(f"{'OK' if not puste and len(czasy) == args.n else 'BLAD':6} T={t}: "
              f"{len(czasy)}/{args.n} odpowiedzi, puste {puste}, sredni czas {sr:.2f} s, "
              f"roznych odpowiedzi {rozne}")
        if t == 0 and rozne > 1:
            print(f"{'BLAD' if args.require_deterministic else 'UWAGA':6} T=0 daje {rozne} rozne "
                  f"odpowiedzi na {len(tresci)}: wykonawca nie jest deterministyczny "
                  f"(sprawdz --parallel serwera)")
            bledy += int(args.require_deterministic)
    return 1 if bledy else 0


if __name__ == "__main__":
    sys.exit(main())
