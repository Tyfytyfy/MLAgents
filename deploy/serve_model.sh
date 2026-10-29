#!/usr/bin/env bash
# Uruchamia serwer vLLM z jednym modelem (API zgodne z OpenAI) - bez docker compose.
# Przy compose ten sam serwer startuje jako usluga `vllm` (docker-compose.yml).
#
#   MODEL=Qwen/Qwen3.8-27B bash deploy/serve_model.sh
#
# Zmienne: MODEL (repo HF, wymagane), SERVED_NAME (nazwa w API, domyslnie = MODEL),
# MAX_MODEL_LEN (domyslnie 32768 - prompt petli + kod miesci sie z zapasem), GPU_UTIL
# (0.90), TP (tensor parallel, 1), PORT (8000), VLLM_IMAGE (przypieta wersja),
# HF_CACHE (katalog wag, domyslnie ~/.cache/huggingface).
#
# Nazwe modelu, jego wersje (rewizje HF) i VLLM_IMAGE zapisac w manifescie przebiegu:
# inne wagi albo inny silnik to inny wykonawca, wiec inne epsilon.
set -euo pipefail
: "${MODEL:?Ustaw MODEL, np. MODEL=Qwen/Qwen3.8-27B}"
VLLM_IMAGE="${VLLM_IMAGE:-vllm/vllm-openai:v0.32.0}"
SERVED_NAME="${SERVED_NAME:-$MODEL}"
PORT="${PORT:-8000}"
HF_CACHE="${HF_CACHE:-$HOME/.cache/huggingface}"
mkdir -p "$HF_CACHE"

exec docker run --rm --gpus all --ipc=host \
  -p "127.0.0.1:${PORT}:8000" \
  -v "$HF_CACHE:/root/.cache/huggingface" \
  ${HF_TOKEN:+-e HF_TOKEN} \
  "$VLLM_IMAGE" \
  --model "$MODEL" \
  --served-model-name "$SERVED_NAME" \
  --max-model-len "${MAX_MODEL_LEN:-32768}" \
  --gpu-memory-utilization "${GPU_UTIL:-0.90}" \
  --tensor-parallel-size "${TP:-1}" \
  --seed 0
