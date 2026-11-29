"""Ile odpowiedzi JSON rundy 1 nowy parser odczytałby inaczej niż stary (protokół §9 w. 4), na wykonawcę.

Źródło: logi `log_loops_<wykonawca>_<w>.txt` (bloki „Raw JSON string: … Cleaned JSON:” wypisywane przy błędzie parsowania),
tylko część sprzed pierwszego zbioru __s1 (runda 2). Stary parser odtworzony wiernie (usuwanie //, /* */, sklejanie
białych znaków). Kategorie: recovered (stary {} → nowy obiekt), damaged (stary obiekt ≠ nowy: treść stringu zmieniona
przez czyszczenie), worse (stary obiekt → nowy {}), same.

  python -m experiments.worldcist.parser_recoveries --logs …/main --json …/parser_recoveries.json
"""
import argparse
import contextlib
import io
import json
import re
from pathlib import Path

from mlagents.utils.extract_json import extract_json_from_output as new_parser


def old_parser(s: str) -> dict:
    """Parser sprzed c54f738 (bez wypisywania)."""
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass
    s = re.sub(r"//.*", "", s)
    s = re.sub(r"/\*.*?\*/", "", s, flags=re.DOTALL)
    s = re.sub(r"\s+", " ", s).strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        return {}


def blocks(logs: Path) -> dict[str, list[str]]:
    out = {}
    for fn in sorted(logs.glob("log_loops_*.txt")):
        t = fn.read_text(encoding="utf-8", errors="replace")
        i = t.find("__s1")
        if i != -1:
            t = t[:t.rfind("\n", 0, i)]
        coder = re.sub(r"^log_loops_|_\d+\.txt$", "", fn.name)
        out.setdefault(coder, []).extend(re.findall(r"Raw JSON string: (.*?)\nCleaned JSON: ", t, re.S))
    return out


def compare(raw: list[str]) -> dict:
    c = {"parse_errors": len(raw), "recovered": 0, "damaged": 0, "worse": 0, "same": 0}
    for b in raw:
        with contextlib.redirect_stdout(io.StringIO()):
            n = new_parser(b)
        o = old_parser(b)
        c["recovered" if not o and n else "damaged" if o and n and o != n else "worse" if o and not n else "same"] += 1
    return c


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", type=Path, required=True)
    ap.add_argument("--json", type=Path, required=True)
    a = ap.parse_args()
    res = {coder: compare(raw) for coder, raw in blocks(a.logs).items()}
    a.json.write_text(json.dumps(res, indent=1), encoding="utf-8")
    for k, v in res.items():
        print(k, v)


if __name__ == "__main__":
    main()
