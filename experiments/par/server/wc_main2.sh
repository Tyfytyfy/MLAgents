#!/bin/bash
# Ciąg dalszy po poprawce parsera (protokół §9 w. 4): koniec rundy 1 (stary obraz) -> powtórka North (nowy) -> kontrole -> runda 2.
S0=$(ls ~/MLAgents/results/worldcist/suite | grep __s0 | tr "\n" " ")
S1=$(ls ~/MLAgents/results/worldcist/suite | grep __s1 | tr "\n" " ")
R=~/MLAgents/results/worldcist
echo "$(date -Is) START2 (czekam na runde 1, pid $1)"
while kill -0 "$1" 2>/dev/null; do sleep 60; done
until WC_COMMIT=3b2fd87 ~/wc_run.sh main suite loops $S0 | tail -2 | grep -q "ETAP loops GOTOWY"; do
  n=$((n+1)); [ "$n" -ge 3 ] && { echo "$(date -Is) RUNDA1 NIEPELNA"; exit 1; }; done
echo "$(date -Is) RUNDA1 GOTOWA ($(wc -l < $R/main/loops.jsonl) wierszy)"
mkdir -p $R/main_north2; [ -f $R/main_north2/plans.jsonl ] || cp -r $R/main/plans $R/main/plans.jsonl $R/main_north2/
CODERS=north-mini-code-1.0 ~/wc_run.sh main_north2 suite loops $S0 || { echo "$(date -Is) NORTH2 NIEPELNA"; exit 1; }
echo "$(date -Is) NORTH2 GOTOWA"
~/wc_run.sh main suite controls || { echo "$(date -Is) KONTROLE NIEPELNE"; exit 1; }
echo "$(date -Is) KONTROLE GOTOWE"
~/wc_run.sh main suite loops $S1 || { echo "$(date -Is) RUNDA2 NIEPELNA"; exit 1; }
echo "$(date -Is) RUNDA2 GOTOWA"
