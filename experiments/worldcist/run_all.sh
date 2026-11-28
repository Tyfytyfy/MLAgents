#!/bin/bash
# Eksperyment WorldCIST na serwerze. Etapy osobno, model po modelu (serwer trzyma jeden model naraz).
# Konfiguracja w MODELS = model albo model+think (tryb myślenia), np. "qwen3.8:27b+think qwen3.8:27b".
# Wznawialne: gotowe klucze są pomijane, po awarii uruchom ten sam etap ponownie.
#   MODELS="..." SUITE=... OUT=... experiments/worldcist/run_all.sh plans|loops|controls [zbiór__s0 ...]
# Pilotaż MUSI mieć osobny OUT, inaczej jego wiersze wejdą do wyników.
set -u
export LANGCHAIN_TRACING_V2=false LANGSMITH_TRACING=false
: "${MODELS:?}" "${SUITE:?}" "${OUT:?}"
STAGE=${1:?plans, loops, controls albo repeat}; shift
REPS=${REPS:-1}; DRAWS=${DRAWS:-1}; WORKERS=${WORKERS:-2}; ITER=${ITER:-8}
CODERS=${CODERS:-$MODELS}   # wykonawcy w loops/controls/repeat (domyślnie wszyscy); planiści zawsze z MODELS
NAMES=("$@"); [ ${#NAMES[@]} -eq 0 ] && mapfile -t NAMES < <(basename -a "$SUITE"/*/)
mkdir -p "$OUT"
exec 9> "$OUT/.lock"; flock -n 9 || { echo "inny przebieg już używa $OUT"; exit 1; }
trap 'kill $(jobs -p) 2>/dev/null' EXIT     # po błędzie żaden proces nie zostaje sierotą
run() {  # run <plan|code> <model> [dodatkowe opcje]: zbiory dzielone na WORKERS procesów
  local st=$1 m=$2 pids=() i w bad=0; shift 2; local -a part
  for ((w = 0; w < WORKERS; w++)); do
    part=(); for ((i = w; i < ${#NAMES[@]}; i += WORKERS)); do part+=("${NAMES[i]}"); done
    [ ${#part[@]} -eq 0 ] && continue
    python -u -m experiments.worldcist.cross_replay "$st" --model "$m" --suite "$SUITE" --out "$OUT" --reps "$REPS" \
      "$@" --datasets "${part[@]}" >> "$OUT/log_${STAGE}_${m//[^A-Za-z0-9.]/_}_$w.txt" 2>&1 9>&- & pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || bad=1; done
  [ "$bad" = 0 ] || { echo "$(date -Is) BŁĄD: $STAGE $m (log w $OUT)"; return 1; }
  echo "$(date -Is) $STAGE $m gotowe"
}
fail=0
case $STAGE in
  plans)    for m in none default $MODELS; do run plan "$m" || fail=1; done ;;
  loops)    for m in $CODERS; do run code "$m" --iterations "$ITER" --draws "$DRAWS" --planners $MODELS || fail=1; done ;;
  controls) for m in $CODERS; do run code "$m" --iterations 1 --draws "$DRAWS" --planners none default || fail=1; done ;;
  repeat)   for m in $CODERS; do run code "$m" --iterations "$ITER" --draws 2 --planners "$m" || fail=1; done ;;  # runda 3: przekątna, 2. powtórka
  *) echo "nieznany etap $STAGE"; exit 2 ;;
esac
for f in plans loops orders; do [ -f "$OUT/$f.jsonl" ] && echo "$f: $(wc -l < "$OUT/$f.jsonl") wierszy"; done
[ "$fail" = 0 ] && echo "$(date -Is) ETAP $STAGE GOTOWY" || { echo "$(date -Is) ETAP $STAGE NIEPEŁNY: uruchom ponownie"; exit 1; }
