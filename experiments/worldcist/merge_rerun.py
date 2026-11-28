"""Złożenie katalogu do analizy głównej: przebiegi z MAIN, w których przebiegi wykonawcy z RERUN są podmienione.

Protokół §9 wersja 4: runda 1 wykonawcy North powtórzona po poprawce parsera JSON. Wynik do analizy głównej to MAIN z
podmienionymi kluczami z RERUN (te same klucze, ten sam plan); MAIN bez zmian zostaje do analizy wrażliwości.
Podmieniane są wiersze loops i zdarzenia o tych kluczach; plany, kontrole (orders) i modele z MAIN.

  python -m experiments.worldcist.merge_rerun --main …/main --rerun …/main_north2 --out …/main_merged
"""
import argparse
import json
import shutil
from pathlib import Path

from experiments.worldcist.cross_replay import read_rows


def lines(path: Path):
    for line in path.open(encoding="utf-8") if path.exists() else []:
        try:
            yield json.loads(line)
        except ValueError:
            continue


def merge(main: Path, rerun: Path, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    new = read_rows(rerun / "loops.jsonl")
    keys = {tuple(r["key"]) for r in new}
    old = [r for r in read_rows(main / "loops.jsonl") if tuple(r["key"]) not in keys]
    with (out / "loops.jsonl").open("w", encoding="utf-8") as f:
        for r in old + new:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (out / "events.jsonl").open("w", encoding="utf-8") as f:
        n_ev = 0
        for src, keep in ((main, lambda e: tuple(e.get("key") or ()) not in keys), (rerun, lambda e: e.get("stage") != "plan")):
            for e in lines(src / "events.jsonl"):
                if keep(e):
                    f.write(json.dumps(e, ensure_ascii=False) + "\n")
                    n_ev += 1
    for name in ("plans.jsonl", "orders.jsonl", "models.jsonl"):
        if (main / name).exists():
            shutil.copy(main / name, out / name)
    with (out / "models.jsonl").open("a", encoding="utf-8") as f:
        for r in lines(rerun / "models.jsonl"):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    if (main / "plans").exists() and not (out / "plans").exists():
        shutil.copytree(main / "plans", out / "plans")
    return {"replaced": len(keys), "kept": len(old), "events": n_ev}


def main() -> None:
    ap = argparse.ArgumentParser()
    for a in ("--main", "--rerun", "--out"):
        ap.add_argument(a, type=Path, required=True)
    a = ap.parse_args()
    print(merge(a.main, a.rerun, a.out))


if __name__ == "__main__":
    main()
