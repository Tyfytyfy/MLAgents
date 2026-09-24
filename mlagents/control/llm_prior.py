"""Prior na akcje sterownika zaproponowany przez LLM z profilu zbioru.

Formalnie: to jest wylacznie prior Beta na ramionach. Thompson z informatywnym priorem ma te
same gwarancje co z Beta(1,1) — prior przesuwa punkt startu, nie zmienia reguly decyzyjnej ani
dowodu (docs/teoria.md §3, §4). To rozni sie zasadniczo od pomyslu "LLM daje nagrode":
nagroda jest sygnalem uczacym i musi byc odtwarzalna oraz ograniczona, prior nie musi.

Zmierzone tlo: prior policzony z dziennika przebiegow na zbiorach BEZ zapasu zaszkodzil
(-0,019 na vehicle, ablacja C1), bo przenosil wiedze "zadna akcja nic nie daje". Prior od
LLM-a jest wiec hipoteza do zmierzenia, nie ulepszeniem z zalozenia.
"""

import json
import re

N_EFF = 4.0          # sila prioru w jednostkach obserwacji; 4 = kilka pierwszych iteracji

PROMPT = """You are choosing where to start improving a machine-learning pipeline.

{profile}

The current best pipeline is:
{best}

A controller will now pick, in each iteration, ONE aspect of the pipeline to change. These are
the available actions:
{actions}

Rank the actions from most to least promising FOR THIS DATASET, judging from the profile
(rows/features, class balance, skew, scales, duplicates and conflicting labels, landmarks) and
from what the current pipeline already contains. An action that cannot help here (for example
scaling a tree-based model, or encoding when there are no categorical columns) belongs last.

Return ONLY JSON: {{"ranking": ["<best>", ..., "<worst>"], "reasoning": "one sentence"}}
"""

DESCRIPTIONS = {
    "HYPERPARAMETERS": "tune the hyperparameters of the current model",
    "ALGORITHM_SELECTION": "replace the model with a different family",
    "feature_selection": "add or change feature selection / dimensionality reduction",
    "scaling_method": "change the scaler",
    "encoding_method": "change how categorical columns are encoded",
    "class_balancing": "add resampling or class weights",
    "derived_features": "derive new features from existing columns",
    "decision_rule": "wrap the pipeline in a decision rule over predicted probabilities",
    "ensemble": "combine several model families into an ensemble",
}


def ask_llm_prior(profile: str, actions: list[str], best_code: str, llm) -> tuple[dict, str]:
    """{akcja: [alpha, beta]} oraz uzasadnienie. Rzuca wyjatkiem, gdy odpowiedz jest nie do uzycia."""
    listing = "\n".join(f"  {a} — {DESCRIPTIONS.get(a, '')}" for a in actions)
    best = (best_code or "(no pipeline yet)")[:1200]
    raw = llm.invoke(PROMPT.format(profile=profile, actions=listing, best=best))
    text = raw.content if isinstance(raw.content, str) else str(raw.content)
    text = re.sub(r"```(?:json)?", "", text)
    parsed = json.loads(text[text.find("{"):text.rfind("}") + 1])
    order = [a for a in parsed.get("ranking", []) if a in actions]
    order += [a for a in actions if a not in order]
    k = len(order)
    prior = {}
    for i, a in enumerate(order):
        # liniowo od 0,75 (najlepsza) do 0,25 (najgorsza) — celowo lagodnie, zeby prior
        # nie przeslonil pomiaru w pierwszych iteracjach
        w = 0.75 - 0.5 * (i / max(k - 1, 1))
        prior[a] = [round(1 + N_EFF * w, 3), round(1 + N_EFF * (1 - w), 3)]
    return prior, str(parsed.get("reasoning", ""))[:200]
