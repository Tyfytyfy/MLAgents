#!/bin/bash
# WorldCIST: uruchomienie etapu w kontenerze runnera (projekt mlagents, ta sama brama do modelu co dotad).
#   ~/wc_run.sh <OUT> <SUITE> <etap> [zbiory...]     np. ~/wc_run.sh pilot pilot_suite plans vehicle__s0
cd ~/MLAgents_wc
export GIT_COMMIT=${WC_COMMIT:-c54f738} RESULTS_DIR=$HOME/MLAgents/results
OUT=$1; SUITE=$2; shift 2
MODELS="qwen3.8:27b+think qwen3.8:27b devstral-small-2 north-mini-code-1.0 qwen3.5:9b+think"
sudo -n -E docker compose -p mlagents -f docker-compose.yml -f deploy/compose.remote-llm.yml --env-file deploy/server.env \
  run --rm --no-deps -e WORKERS=${WORKERS:-2} -e ITER=${ITER:-8} -e MODELS="$MODELS" -e CODERS="${CODERS:-}" -e LANGCHAIN_TRACING_V2=false \
  -e SUITE=/app/results/worldcist/$SUITE -e OUT=/app/results/worldcist/$OUT runner bash experiments/worldcist/run_all.sh "$@"
