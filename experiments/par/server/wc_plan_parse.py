import re, json, contextlib, io, sys
from pathlib import Path
from experiments.worldcist.parser_recoveries import old_parser
from mlagents.utils.extract_json import extract_json_from_output as new_parser
for fn in sorted(Path(sys.argv[1]).glob("log_plans_*.txt")):
    t = fn.read_text(encoding="utf-8", errors="replace")
    raws = re.findall(r"Raw JSON string: (.*?)\nCleaned JSON: ", t, re.S)
    if not raws: continue
    for i, b in enumerate(raws):
        with contextlib.redirect_stdout(io.StringIO()):
            n = new_parser(b)
        o = old_parser(b)
        cat = "recovered" if not o and n else "damaged" if o and n and o != n else "worse" if o and not n else ("same_empty" if not o else "same")
        print(fn.name, i, cat, len(b), repr(b[-80:]) if cat in ("same_empty","recovered") else "")
