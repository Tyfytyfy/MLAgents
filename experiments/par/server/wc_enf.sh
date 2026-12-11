#!/bin/bash
# PAR, ramię ENF z kontrolą jednoczesną (par_automation/protokol_v2.md §6.3). Wznawialne (gotowe klucze pomijane).
# Qwen3.8 bez myślenia i North, przekątna, s0, losowania 0–5, plan zamrożony jak w repeat_par. Dwa ramiona:
# on (--enforce-ast) i off (kontrola), osobne katalogi, ten sam obraz. Kolejność ramion losowana w bloku
# (model, zbiór) ziarnem 20261210, zapisana w arm_order.json przed startem.
set -u
R=$HOME/MLAgents/results; BASE=par/enf; IMG=${IMG:?ustaw IMG=enf-<hash>}
for ARM in on off; do
  mkdir -p $R/$BASE/$ARM
  [ -f $R/$BASE/$ARM/plans.jsonl ] || { cp $R/worldcist/repeat_par/plans.jsonl $R/$BASE/$ARM/; cp -r $R/worldcist/repeat_par/plans $R/$BASE/$ARM/; }
done
[ -f $R/$BASE/arm_order.json ] || python3 - <<PY
import json, random
rng = random.Random(20261210)
order = {}
for m in ("qwen3.8:27b", "north-mini-code-1.0"):
    for ds in ("credit-approval", "eucalyptus", "qsar-biodeg", "cylinder-bands", "mfeat-zernike", "splice"):
        a = ["on", "off"]; rng.shuffle(a); order[f"{m}|{ds}"] = a
json.dump(order, open("$R/$BASE/arm_order.json", "w"), indent=1)
PY
cd ~/MLAgents_enf
export GIT_COMMIT=$IMG RESULTS_DIR=$R
G0="credit-approval eucalyptus qsar-biodeg"; G1="cylinder-bands mfeat-zernike splice"
stream() {   # $1 model, $2.. zbiory: kolejno zbiór po zbiorze, ramiona w wylosowanej kolejności
  local M=$1; shift
  for D in "$@"; do
    for ARM in $(python3 -c "import json;print(' '.join(json.load(open('$R/$BASE/arm_order.json'))['$M|$D']))"); do
      FLAG=""; [ $ARM = on ] && FLAG="--enforce-ast"
      sudo -n -E docker compose -p mlagents -f docker-compose.yml -f deploy/compose.remote-llm.yml --env-file deploy/server.env \
        run --rm --no-deps -T -e LANGCHAIN_TRACING_V2=false -e LANGSMITH_TRACING=false runner \
        python -u -m experiments.worldcist.cross_replay code --model "$M" --suite /app/results/worldcist/suite \
        --out /app/results/$BASE/$ARM --reps 1 --draws 6 --iterations 8 --planners "$M" --datasets ${D}__s0 $FLAG \
        >> $R/$BASE/log_${ARM}_${M//[^A-Za-z0-9.]/_}_${D}.txt 2>&1
      echo "$(date -Is) $M $D $ARM: $(cat $R/$BASE/$ARM/loops.jsonl 2>/dev/null | wc -l) wierszy w $ARM"
    done
  done
}
echo "$(date -Is) START obraz mlagents:$IMG"
for M in qwen3.8:27b north-mini-code-1.0; do
  stream $M $G0 &
  stream $M $G1 &
  wait
  echo "$(date -Is) $M gotowe"
done
echo "$(date -Is) KONIEC"
