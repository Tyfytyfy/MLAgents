"""Narzędzia do pracy z kodem: czytaj, edytuj jedną sekcję, porównaj z najlepszym.

Dziś generator ma jeden ruch — dostaje wszystko, oddaje cały skrypt jako string JSON.
Cztery zmierzone skutki tego jednego ruchu: 76 linii, żeby zmienić jedną; JSON pada na
escapowaniu (model lokalny: 0 udanych iteracji); ten sam kod w kółko; kopiowanie
przykładu. Edycja jednej sekcji usuwa pierwsze dwa, a razem z `quick_eval` — trzeci.

Roboczy kod trzymany jest w state["working_code"]. Narzędzia go mutują; węzeł czyta
go po zakończeniu pętli narzędziowej.
"""

import difflib
import re

from mlagents.codegen.evaluation_template import MANAGED_SECTIONS
from mlagents.tools.registry import Tool, register

SECTIONS = ("IMPORTS", "DATA_LOADING", "FEATURE_ENGINEERING", "DATA_SPLITTING", "SCALING",
            "ALGORITHM_SELECTION", "HYPERPARAMETERS", "MODEL_TRAINING", "PREDICTION",
            "FEATURE_IMPORTANCE")
READ_ONLY = set(MANAGED_SECTIONS)


def _section_re(name: str) -> re.Pattern:
    return re.compile(rf"(^[ \t]*#\s*===\s*{name}_START\s*===[ \t]*\n)(.*?)(^[ \t]*#\s*===\s*{name}_END\s*===)",
                      re.DOTALL | re.MULTILINE)


def _current(state) -> str:
    return state.get("working_code") or ""


def read_code(state, section: str | None = None) -> str:
    code = _current(state)
    if not code:
        return "(brak kodu roboczego)"
    if section:
        m = _section_re(section.upper()).search(code)
        if not m:
            return f"brak sekcji {section}; dostepne: {', '.join(SECTIONS)}"
        body = m.group(2)
        tag = "  [TYLKO DO ODCZYTU]" if section.upper() in READ_ONLY else ""
        return f"# === {section.upper()} ==={tag}\n{body}"
    lines = code.split("\n")
    out = []
    for i, l in enumerate(lines, 1):
        m = re.match(r"\s*#\s*===\s*(\w+)_START", l)
        if m and m.group(1) in READ_ONLY:
            out.append(f"{i:4} {l}   # [TYLKO DO ODCZYTU]")
        else:
            out.append(f"{i:4} {l}")
    return "\n".join(out)


def edit_section(state, section: str, code: str) -> str:
    name = (section or "").upper()
    if name in READ_ONLY:
        return (f"ODMOWA: sekcja {name} jest czescia protokolu ewaluacji i nie podlega edycji. "
                f"Edytowalne: {', '.join(s for s in SECTIONS if s not in READ_ONLY)}")
    if name not in SECTIONS:
        return f"nieznana sekcja {name}; dostepne: {', '.join(SECTIONS)}"
    current = _current(state)
    pattern = _section_re(name)
    m = pattern.search(current)
    if not m:
        return f"brak sekcji {name} w kodzie roboczym"
    # agent czesto wkleja markery sekcji w tresci - usuwamy je, inaczej sie powielaja
    code = re.sub(r"^[ \t]*#\s*===\s*\w+_(START|END)\s*===[ \t]*\n?", "", code or "", flags=re.M)
    new_body = code if code.endswith("\n") else code + "\n"
    updated = pattern.sub(lambda mm: mm.group(1) + new_body + mm.group(3), current, count=1)
    try:
        compile(updated, "<working>", "exec")
    except SyntaxError as exc:
        return f"ODRZUCONE: po edycji kod nie kompiluje sie - linia {exc.lineno}: {exc.msg}. Sekcja NIE zmieniona."
    state["working_code"] = updated
    state.setdefault("edit_history", []).append({"section": name, "chars": len(new_body)})
    before, after = m.group(2).count("\n"), new_body.count("\n")
    return f"OK: sekcja {name} podmieniona ({before} -> {after} linii). Kod kompiluje sie."


def diff_vs_best(state) -> str:
    best = (state.get("current_best_solution") or {}).get("generated_code") or ""
    current = _current(state)
    if not best:
        return "(brak najlepszego rozwiazania do porownania)"
    if best == current:
        return "kod roboczy jest IDENTYCZNY z najlepszym dotad"
    d = list(difflib.unified_diff(best.splitlines(), current.splitlines(),
                                  "najlepszy", "roboczy", lineterm="", n=1))
    body = "\n".join(l for l in d[2:] if not l.startswith("@@"))
    return body[:2500] if body else "(brak roznic w tresci)"


register(Tool("read_code", "Bieżący kod roboczy z numerami linii; sekcje protokołu oznaczone jako tylko do odczytu. "
              "Podaj `section`, żeby zobaczyć jedną sekcję.",
              {"section": {"type": "string", "description": "opcjonalnie: nazwa sekcji"}}, read_code))
register(Tool("edit_section", "Podmienia treść JEDNEJ sekcji. Sekcje protokołu (DATA_SPLITTING, MODEL_TRAINING, "
              "PREDICTION) są odrzucane. Kod musi się kompilować, inaczej edycja jest odrzucana.",
              {"section": {"type": "string"}, "code": {"type": "string", "description": "nowa treść sekcji, bez znaczników"}},
              edit_section, required=["section", "code"]))
register(Tool("diff_vs_best", "Różnica między kodem roboczym a najlepszym rozwiązaniem dotąd.", {}, diff_vs_best))
