#!/bin/bash
# WorldCIST, eksperyment główny: plany -> bramka 1 -> runda 1 (s0) -> kontrole -> runda 2 (s1). Każdy etap wznawialny.
S0=$(ls ~/MLAgents/results/worldcist/suite | grep __s0 | tr "\n" " ")
S1=$(ls ~/MLAgents/results/worldcist/suite | grep __s1 | tr "\n" " ")
echo "$(date -Is) START"
~/wc_run.sh main suite plans || { echo "$(date -Is) PLANY NIEPELNE"; exit 1; }
cd ~/MLAgents_wc && sudo -n docker run --rm --network none -v $HOME/MLAgents/results:/app/results mlagents:3b2fd87 \
  python -m experiments.worldcist.gate --suite /app/results/worldcist/suite --out /app/results/worldcist/main
echo "$(date -Is) BRAMKA1 exit $?"
~/wc_run.sh main suite loops $S0 || { echo "$(date -Is) RUNDA1 NIEPELNA"; exit 1; }
echo "$(date -Is) RUNDA1 GOTOWA"
~/wc_run.sh main suite controls || { echo "$(date -Is) KONTROLE NIEPELNE"; exit 1; }
echo "$(date -Is) KONTROLE GOTOWE"
~/wc_run.sh main suite loops $S1 || { echo "$(date -Is) RUNDA2 NIEPELNA"; exit 1; }
echo "$(date -Is) RUNDA2 GOTOWA"
