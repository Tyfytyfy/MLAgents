#!/bin/bash
# Ocena holdoutu rundy 1 (analiza główna: main + powtórka North). Wznawialna; po rundzie 2 uruchomić ponownie (dołoży nowe klucze).
R=/app/results/worldcist
H="sudo -n docker run --rm --cpus 6 --network none -e LANGCHAIN_TRACING_V2=false -v $HOME/MLAgents/results:/app/results -v $HOME/worldcist_holdout:/holdout:ro mlagents:c54f738"
echo "$(date -Is) START"
$H python -m experiments.worldcist.merge_rerun --main $R/main --rerun $R/main_north2 --out $R/main_merged
for a in "--source loops" "--source orders" "--source loops --iteration0"; do
  nice -n 10 $H python -m experiments.worldcist.holdout_eval --suite $R/suite --holdout /holdout --out $R/main_merged --workers 2 $a; echo "$(date -Is) holdout $a exit $?"
done
$H python -m experiments.worldcist.baseline --suite $R/suite --holdout /holdout --out $R/main_merged/baseline.json; echo "$(date -Is) baseline exit $?"
