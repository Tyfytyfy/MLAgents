import re, sys, contextlib, io
from pathlib import Path
from mlagents.utils.extract_json import extract_json_from_output as new_parser
from experiments.worldcist.parser_recoveries import old_parser
t = Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
for m in re.finditer(r"=== TARGET AGENT RAW RESPONSE ===\n((?:(?!=== TARGET AGENT RAW RESPONSE ===).)*?)\n=== END TARGET RESPONSE ===\nTraceback", t, re.S):
    b = m.group(1)
    with contextlib.redirect_stdout(io.StringIO()):
        n = new_parser(b)
    print(len(b), "old:", bool(old_parser(b)), "new:", bool(n), list(n)[:5] if n else "", "| pełny plan:", "target_variable" in (n or {}))
print("blocks", len(re.findall(r"END TARGET RESPONSE ===\nTraceback", t)))
