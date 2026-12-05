#!/bin/bash
# PAR, powtarzalność, część 2: pozostałe 3 modele na przekątnej, po zakończeniu wc_repeat.sh. Wznawialne.
set -u
R=$HOME/MLAgents/results/worldcist; OUT=repeat_par
until grep -q KONIEC ~/wc_repeat.log; do sleep 300; done
python3 - <<PY
import json
p = "$R/$OUT/loops.jsonl"
have = {tuple(json.loads(l)["key"]) for l in open(p) if l.strip()}
with open(p, "a") as f:
    for l in open("$R/main_merged/loops.jsonl"):
        r = json.loads(l); k = r["key"]
        if k[0] == k[1] and k[1] in ("qwen3.8_27b_think", "devstral_small_2", "qwen3.5_9b_think") \
                and k[2].endswith("__s0") and k[4] == 0 and tuple(k) not in have:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
PY
cd ~/MLAgents_wc
export GIT_COMMIT=c54f738 RESULTS_DIR=$HOME/MLAgents/results
DS0="credit-approval__s0 eucalyptus__s0 qsar-biodeg__s0"; DS1="cylinder-bands__s0 mfeat-zernike__s0 splice__s0"
echo "$(date -Is) START2"
for M in qwen3.8:27b+think devstral-small-2 qwen3.5:9b+think; do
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
echo "$(date -Is) KONIEC2"
