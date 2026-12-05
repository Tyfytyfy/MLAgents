#!/bin/bash
# PAR: powtarzalność przebiegu. Przekątna qwen3.8:27b i north-mini-code-1.0, 6 zbiorów fold 1 (s0), ten sam zamrożony
# plan, losowania 1–3 (nowe ziarna); losowanie 0 skopiowane z main_merged. Wznawialne (gotowe klucze pomijane).
set -u
R=$HOME/MLAgents/results/worldcist; OUT=repeat_par
mkdir -p $R/$OUT
if [ ! -f $R/$OUT/plans.jsonl ]; then
  cp $R/main_merged/plans.jsonl $R/$OUT/; cp -r $R/main_merged/plans $R/$OUT/
  python3 - <<PY
import json
with open("$R/$OUT/loops.jsonl", "w") as f:
    for l in open("$R/main_merged/loops.jsonl"):
        r = json.loads(l); k = r["key"]
        if k[0] == k[1] and k[1] in ("qwen3.8_27b", "north_mini_code_1.0") and k[2].endswith("__s0") and k[4] == 0:
            f.write(l if l.endswith("\n") else l + "\n")
PY
fi
cd ~/MLAgents_wc
export GIT_COMMIT=c54f738 RESULTS_DIR=$HOME/MLAgents/results
DS0="credit-approval__s0 eucalyptus__s0 qsar-biodeg__s0"; DS1="cylinder-bands__s0 mfeat-zernike__s0 splice__s0"
echo "$(date -Is) START"
for M in qwen3.8:27b north-mini-code-1.0; do
  for DS in "$DS0" "$DS1"; do
    sudo -n -E docker compose -p mlagents -f docker-compose.yml -f deploy/compose.remote-llm.yml --env-file deploy/server.env \
      run --rm --no-deps -T -e LANGCHAIN_TRACING_V2=false -e LANGSMITH_TRACING=false runner \
      python -u -m experiments.worldcist.cross_replay code --model "$M" --suite /app/results/worldcist/suite \
      --out /app/results/worldcist/$OUT --reps 1 --draws 4 --iterations 8 --planners "$M" --datasets $DS \
      >> $R/$OUT/log_repeat_${M//[^A-Za-z0-9.]/_}_${DS%%__*}.txt 2>&1 &
  done
  wait
  echo "$(date -Is) $M gotowe: $(wc -l < $R/$OUT/loops.jsonl) wierszy"
done
echo "$(date -Is) KONIEC"
