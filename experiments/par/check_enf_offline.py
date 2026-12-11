"""Test 3 z protokołu PAR §6.2: D liczone w ścieżce ENF (enf_check) = D offline (detektor_ast_rundy.json).

Losuje 50 rund z M (ziarno 20261206), czyta zapisane pliki lidera i rundy (po podmianie protokołu, tak jak w pętli)
i porównuje zbiór D z `enf_check` z polem `ast` zapisanym przy walidacji detektora. Uruchamiać na serwerze:

    python -m experiments.par.check_enf_offline --rounds detektor_ast_rundy.json --root ~/MLAgents/results/worldcist
"""
import argparse
import json
import random
from pathlib import Path

from mlagents.control.enf import enf_check


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=Path, required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("-n", type=int, default=50)
    args = ap.parse_args()
    rounds = [r for r in json.loads(args.rounds.read_text(encoding="utf-8")) if r.get("ast") is not None]
    sample = random.Random(20261206).sample(rounds, args.n)
    zgodne, rozne = 0, []
    for r in sample:
        d = args.root / r["dir"]
        leader = (d / f"code_{r['leader']}.py").read_text(encoding="utf-8")
        new = (d / f"code_{r['it']}_{r['rev']}.py").read_text(encoding="utf-8")
        _, got, _ = enf_check(r["req"], leader, new)
        if got is not None and sorted(got) == sorted(r["ast"]):
            zgodne += 1
        else:
            rozne.append({"dir": r["dir"], "it": r["it"], "rev": r["rev"], "offline": r["ast"], "enf": got})
    print(json.dumps({"n": len(sample), "zgodne": zgodne, "rozne": rozne}, ensure_ascii=False, indent=1))
    raise SystemExit(0 if not rozne else 1)


if __name__ == "__main__":
    main()
