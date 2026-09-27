"""Prior na akcje sterownika zaproponowany przez LLM z profilu zbioru.

Formalnie: to jest wylacznie prior Beta na ramionach. Thompson z informatywnym priorem ma te
same gwarancje co z Beta(1,1) — prior przesuwa punkt startu, nie zmienia reguly decyzyjnej ani
dowodu (docs/czytaj/08_teoria.md §3, §4). To rozni sie zasadniczo od pomyslu "LLM daje nagrode":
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

The pipeline measured so far and its result:
{best}

{result}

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


def result_block(metrics: dict, value: float | None) -> str:
    """Co juz wiadomo o dzialaniu obecnego pipeline'u — tym samym jezykiem, co profil bledow
    w prompcie generatora: wynik, klasy najslabsze, pary najczesciej mylone."""
    if not metrics:
        return "No measurement yet."
    out = []
    acc, auc = metrics.get("accuracy", value), metrics.get("roc_auc")
    if acc is not None:
        out.append(f"Measured: accuracy {acc:.4f}" + (f", ROC-AUC {auc:.4f}" if auc else "")
                   + (" — ranking is much better than labelling, which points at the decision rule"
                      if (auc and acc and auc - acc > 0.12) else ""))
    if metrics.get("fold_std") is not None:
        out.append(f"Spread across folds: {metrics['fold_std']:.4f}")
    rec = (metrics.get("per_class") or {}).get("recall") or {}
    sup = (metrics.get("per_class") or {}).get("support") or {}
    if rec:
        worst = sorted(rec.items(), key=lambda kv: kv[1])[:3]
        out.append("Weakest classes (recall, support): "
                   + ", ".join(f"{k}: {v:.2f} (n={sup.get(k, '?')})" for k, v in worst))
    conf = metrics.get("confusions") or []
    if conf:
        out.append("Most confused pairs (true->pred: count): "
                   + ", ".join(f"{a}->{b}: {n}" for a, b, n in conf[:4]))
    return "\n".join(out)


def ask_llm_prior(profile: str, actions: list[str], best_code: str, llm,
                  metrics: dict | None = None, value: float | None = None) -> tuple[dict, str]:
    """{akcja: [alpha, beta]} oraz uzasadnienie. Rzuca wyjatkiem, gdy odpowiedz jest nie do uzycia."""
    listing = "\n".join(f"  {a} — {DESCRIPTIONS.get(a, '')}" for a in actions)
    best = (best_code or "(no pipeline yet)")[:1200]
    raw = llm.invoke(PROMPT.format(profile=profile, actions=listing, best=best,
                                   result=result_block(metrics or {}, value)))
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
