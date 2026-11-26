"""Bramka 1 (przed główną siatką): czy modele analizy w ogóle proponują różne plany.

Warunek zapisany z góry: w co najmniej 4 z 6 zbiorów modele różnią się skalerem, kolumnami do usunięcia
albo pierwszym algorytmem. Liczą się tylko pola mierzalne (`adherence`). Kod wyjścia 0 = przejście.

    python -m experiments.worldcist.gate --suite S --out O [--need 4]
"""

import argparse
from collections import defaultdict
from pathlib import Path

import pandas as pd
import yaml

from experiments.worldcist.cross_replay import NO_LLM, read_rows


def check(rows: list[dict], suite: Path) -> dict:
    """Zbiór bazowy przechodzi, gdy w podziale s0 plany modeli różnią się w co najmniej jednym mierzalnym polu
    (ta sama definicja co komórka informatywna w analizie)."""
    from experiments.worldcist.analyze import FIELDS, requirement
    meta, by = {}, defaultdict(lambda: defaultdict(set))
    for r in rows:
        if not r["ok"] or r["planner"] in NO_LLM:
            continue
        ds = r["dataset"]
        if ds not in meta:
            cfg = yaml.safe_load((suite / ds / "config.yaml").read_text(encoding="utf-8"))
            meta[ds] = (list(pd.read_csv(suite / ds / cfg["dataset_path"], nrows=1).columns), cfg["target_column"])
        for f in FIELDS:
            v = requirement(r, f, *meta[ds])
            if v is not None:
                by[ds][f].add(v)
    informative = {ds: [f for f, v in fs.items() if len(v) > 1] for ds, fs in by.items()}
    bases = sorted({ds.split("__")[0] for ds, f in informative.items() if f and ds.endswith("__s0")})
    return {"fields": {ds: {f: sorted(map(str, v)) for f, v in fs.items()} for ds, fs in by.items()},
            "informative": informative, "bases_ok_s0": bases, "failed_plans": [r["key"] for r in rows if not r["ok"]]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--suite", type=Path, required=True)
    ap.add_argument("--need", type=int, default=4)
    args = ap.parse_args()
    res = check(read_rows(args.out / "plans.jsonl"), args.suite)
    for ds, f in sorted(res["fields"].items()):
        print(ds, f, "| informatywne:", res["informative"].get(ds))
    print("zbiory bazowe z informatywnym s0:", res["bases_ok_s0"], "| nieudane plany:", len(res["failed_plans"]))
    ok = len(res["bases_ok_s0"]) >= args.need
    print("BRAMKA 1:", "PRZESZŁA" if ok else
          f"NIE PRZESZŁA (potrzeba {args.need}): H2 wypada; promptów ani temperatury NIE zmieniamy (protokół §5)")
    raise SystemExit(0 if ok else 1)

if __name__ == "__main__":
    main()
