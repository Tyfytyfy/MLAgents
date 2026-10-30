#!/usr/bin/env bash
# Test dymny srodowiska: czy na tym serwerze wszystko dziala, zanim pojdzie 51 000 iteracji.
# Bez modelu jezykowego i bez sieci (kroki 1-5). Krok 6 tylko z --with-llm i tylko lokalnie.
#
#   bash deploy/smoke_test.sh              # srodowisko, testy, dane, wykonawca
#   bash deploy/smoke_test.sh --with-llm   # + N wywolan lokalnego modelu (deploy/llm_check.py)
set -uo pipefail
cd "$(dirname "$0")/.."

BLEDY=0
krok() { echo; echo "=== $1 ==="; }
wynik() { if [ "$1" -eq 0 ]; then echo "--> OK"; else echo "--> BLAD"; BLEDY=$((BLEDY + 1)); fi; }

krok "1. Wersje i spojnosc pakietow"
python - <<'PY'
import platform
from importlib.metadata import version
print("python", platform.python_version())
for m in ["scikit-learn", "imbalanced-learn", "optuna", "xgboost", "lightgbm", "catboost", "numpy",
          "pandas", "scipy", "langgraph", "langchain-openai", "openai"]:
    print(f"  {m:18} {version(m)}")
PY
pip check; wynik $?

krok "2. Izolacja: kod generowany nie moze doinstalowac pakietow"
python - <<'PY'
import os, sys, sysconfig
uid = os.getuid() if hasattr(os, "getuid") else -1
zapis = os.access(sysconfig.get_paths()["purelib"], os.W_OK)
print(f"uid={uid}, zapis do site-packages: {zapis}")
sys.exit(0 if (uid != 0 and not zapis) or os.getenv("MLAGENTS_SMOKE_ALLOW_ROOT") else 1)
PY
wynik $?

krok "3. Testy jednostkowe"
python -m pytest -p no:cacheprovider 2>&1 | grep -E "passed|failed|error"; wynik "${PIPESTATUS[0]}"

krok "4. Dane programu (sumy SHA-256)"
python deploy/fetch_data.py --check; wynik $?

krok "5. Wykonawca: prawdziwy kod w formacie generatora, 5 bibliotek"
python deploy/smoke_pipeline.py 2>&1 | grep -E "^(OK|BLAD)"; wynik "${PIPESTATUS[0]}"

if [ "${1:-}" = "--with-llm" ]; then
  krok "6. Model lokalny (${SMOKE_LLM_N:-5} wywolan na temperature)"
  python deploy/llm_check.py --n "${SMOKE_LLM_N:-5}" --temperatures 0 0.7 \
      --warmup "${SMOKE_LLM_WARMUP:-2}" --code-prompt; wynik $?
fi

echo
if [ "$BLEDY" -eq 0 ]; then echo "TEST DYMNY: wszystko OK"; else echo "TEST DYMNY: $BLEDY krok(ow) z bledem"; fi
exit "$BLEDY"
