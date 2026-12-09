"""Arkusz V1 (par_automation/protokol_v2.md §3.1, dodatek A): ślepa ocena ludzka rund.

Próbka: 200 rund z E (po 100 na ramię, warstwy według detektora: czysto wąsko tak / nie, po 50; gdy warstwa ma mniej
niż 50 rund, bierzemy wszystkie, a resztę uzupełniamy z drugiej warstwy), ziarno 20261207, oraz 30 rund z próbki
walidacyjnej M (`slepa_probka_klucz.json`, rundy z D ≠ None), losowanych tym samym generatorem po E.
Powtórka (`--retest`): 30 rund E już ocenionych w V1 (15 na ramię, z `V1_klucz.json`), ziarno 20261211, nowa
kolejność i nowe identyfikatory.

Ślepota: ramiona i źródło (E / M) przemieszane, identyfikatory losowe, komentarze usunięte tokenizerem. Pole
„zgadywane ramię” jest przy każdej rundzie, żeby nie zdradzać, które rundy pochodzą z M.

Wyjście: `arkusz.html` (dla oceniającego) i `klucz.json` (nie otwierać przed końcem oceny).

    python -m experiments.par.make_v1 --rounds /app/results/par/analysis/E/rounds.jsonl \
        --roots on:/app/results/par/enf/on off:/app/results/par/enf/off \
        --m-key /app/experiments/par/slepa_probka_klucz.json --m-root /app/results/worldcist --out /app/results/par/V1
"""
import argparse
import difflib
import hashlib
import html
import io
import json
import random
import tokenize
from pathlib import Path

from mlagents.control.strategy_contract import HINTS
from mlagents.control.compliance_log import saved_code

ACTIONS = ["ALGORITHM_SELECTION", "HYPERPARAMETERS", "class_balancing", "feature_selection", "encoding_method",
           "scaling_method", "derived_features", "ensemble", "decision_rule"]


def strip_comments(code: str) -> str:
    """Usuwa komentarze (tokeny COMMENT); linie, które zawierały tylko komentarz, znikają. Docstringi zostają."""
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(code).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return code
    lines = code.splitlines()
    cut = {}
    for t in toks:
        if t.type == tokenize.COMMENT:
            cut[t.start[0]] = t.start[1]
    out = []
    for i, l in enumerate(lines, 1):
        if i in cut:
            l = l[:cut[i]].rstrip()
            if not l.strip():
                continue
        out.append(l)
    return "\n".join(out) + "\n"


def _run_dir(root: Path, key: list) -> Path:
    planner, coder, dataset, rep, draw = key
    return root / "loops" / planner / coder / f"r{rep}_d{draw}" / dataset


def sample_e(rounds: list, rng: random.Random, per_arm=100, per_stratum=50) -> list:
    out = []
    for arm in ("on", "off"):
        xs = sorted((x for x in rounds if x["tag"] == arm and x["D"] is not None),
                    key=lambda x: (x["key"], x["it"]))
        strata = {s: [x for x in xs if bool(x["clean_narrow"]) == s] for s in (True, False)}
        n, k = per_arm, per_stratum
        take = {s: min(k, len(v)) for s, v in strata.items()}
        for s in (True, False):               # uzupełnienie z drugiej warstwy
            short = k - take[s]
            if short > 0:
                take[not s] = min(len(strata[not s]), take[not s] + short)
        for s in (True, False):
            for x in rng.sample(strata[s], take[s]):
                out.append(dict(x, stratum=s))
        assert sum(take.values()) == n, (arm, take)
    return out


def load_pair(x: dict, roots: dict) -> tuple[str, str]:
    d = _run_dir(roots[x["tag"]], x["key"])
    leader = saved_code(d, x["leader_it"])
    new = (d / f"code_{x['it']}_{x['rev']}.py").read_text(encoding="utf-8")
    return leader, new


def make_item(req: str, leader: str, new: str) -> dict:
    a, b = strip_comments(leader), strip_comments(new)
    diff = list(difflib.unified_diff(a.splitlines(), b.splitlines(), "lider", "runda", n=3, lineterm=""))
    return {"req": req, "diff": diff, "new": b}


PAGE = """<!DOCTYPE html><html lang="pl"><head><meta charset="utf-8"><title>{title}</title>
<style>
body{{font-family:system-ui,sans-serif;max-width:1100px;margin:0 auto;padding:1rem;line-height:1.4}}
.card{{border:1px solid #bbb;border-radius:6px;padding:.8rem;margin:1.2rem 0}}
.card.done{{border-color:#2a7}}
pre{{background:#f6f6f6;padding:.5rem;overflow-x:auto;font-size:12px;max-height:520px}}
.add{{background:#e3f6e3;display:block}} .del{{background:#fbe3e3;display:block}} .hdr{{color:#777;display:block}}
fieldset{{border:none;padding:.2rem 0;margin:0}} legend{{font-weight:600}}
#bar{{position:sticky;top:0;background:#fff;padding:.4rem 0;border-bottom:1px solid #ccc;z-index:1}}
.hint{{color:#555;font-size:13px}}
</style></head><body>
<div id="bar"><b>{title}</b> — ocenione: <span id="cnt">0</span>/{n}
 <button onclick="exp()">Eksportuj oceny (JSON)</button> <span class="hint">stan zapisuje się sam w przeglądarce</span></div>
<details open><summary><b>Instrukcja (dodatek A.1 protokołu)</b></summary>{instr}</details>
{cards}
<script>
const KEY="{store}", N={n};
const st=JSON.parse(localStorage.getItem(KEY)||"{{}}");
function save(){{localStorage.setItem(KEY,JSON.stringify(st));upd();}}
function upd(){{let c=0;document.querySelectorAll('.card').forEach(el=>{{const s=st[el.id]||{{}};
 const ok=s.wykonana&&s.czysto&&s.ramie;el.classList.toggle('done',!!ok);if(ok)c++;}});
 document.getElementById('cnt').textContent=c;}}
document.querySelectorAll('.card').forEach(el=>{{const id=el.id;st[id]=st[id]||{{}};
 el.querySelectorAll('input,textarea').forEach(inp=>{{const f=inp.dataset.f;
  if(inp.type==='radio'){{inp.checked=st[id][f]===inp.value;inp.onchange=()=>{{st[id][f]=inp.value;save();}};}}
  else if(inp.type==='checkbox'){{inp.checked=(st[id][f]||[]).includes(inp.value);inp.onchange=()=>{{
   const s=new Set(st[id][f]||[]);inp.checked?s.add(inp.value):s.delete(inp.value);st[id][f]=[...s];save();}};}}
  else {{inp.value=st[id][f]||"";inp.oninput=()=>{{st[id][f]=inp.value;save();}};}}}});}});
function exp(){{const b=new Blob([JSON.stringify({{arkusz:KEY,oceny:st,czas:new Date().toISOString()}},null,1)],
 {{type:"application/json"}});const a=document.createElement('a');a.href=URL.createObjectURL(b);
 a.download=KEY+"_oceny.json";a.click();}}
upd();
</script></body></html>"""

INSTR = """<ul>
<li>Widzisz zamówioną akcję i diff <i>kod lidera → kod rundy</i> (po podmianie protokołu, bez komentarzy).
Pełny kod rundy jest pod diffem (rozwiń).</li>
<li><b>1. Wykonana:</b> „tak”, jeśli w kodzie zaszła zmiana, która realizuje akcję zgodnie z jej opisem (podpowiedzi
przy akcji). Przykłady: inna rodzina modelu dla zmiany algorytmu; inny skaler dla <code>scaling_method</code>; zmiana
wartości lub przestrzeni hiperparametrów tej samej klasy modelu dla HYPERPARAMETERS.</li>
<li><b>2. Wszystkie wykonane akcje:</b> zaznacz każdą z 9 akcji, która faktycznie zaszła w kodzie.</li>
<li><b>3. Czysto (wąsko):</b> „tak”, jeśli zamówiona akcja jest wykonana i poza nią nic się nie zmieniło. Wyjątek:
przy zmianie algorytmu (ALGORITHM_SELECTION) dopuszczalna jest dowolna zmiana balansowania klas (argument wag klas
modelu albo sampler).</li>
<li><b>4. Zgadywane ramię:</b> ENF albo kontrola (zgadnij przy każdej rundzie).</li>
<li>Zmiany kosmetyczne nie są akcją: komentarze, nazwy zmiennych, kolejność importów, <code>random_state</code>,
<code>n_jobs</code>, <code>verbose</code>.</li>
</ul>"""


def _radio(id_, f, opts):
    return " ".join(f'<label><input type="radio" name="{id_}_{f}" data-f="{f}" value="{v}"> {l}</label>'
                    for v, l in opts)


def render(items: list, title: str, store: str) -> str:
    cards = []
    for it in items:
        i = it["id"]
        d = "\n".join(
            f'<span class="{"add" if l.startswith("+") and not l.startswith("+++") else "del" if l.startswith("-") and not l.startswith("---") else "hdr" if l.startswith("@@") else ""}">{html.escape(l)}</span>'
            for l in it["diff"]) or "(brak różnic tekstowych)"
        hints = "; ".join(HINTS.get(it["req"], []))
        akcje = " ".join(f'<label><input type="checkbox" data-f="akcje" value="{a}"> {a}</label>' for a in ACTIONS)
        cards.append(f"""<div class="card" id="{i}"><h3>{i} — zamówiono: <code>{it['req']}</code></h3>
<div class="hint">opis akcji: {html.escape(hints)}</div>
<pre>{d}</pre>
<details><summary>pełny kod rundy</summary><pre>{html.escape(it['new'])}</pre></details>
<fieldset><legend>1. Wykonana</legend>{_radio(i, "wykonana", [("tak", "tak"), ("nie", "nie"), ("?", "nie da się ocenić")])}</fieldset>
<fieldset><legend>2. Wszystkie wykonane akcje</legend>{akcje}</fieldset>
<fieldset><legend>3. Czysto (wąsko)</legend>{_radio(i, "czysto", [("tak", "tak"), ("nie", "nie"), ("?", "nie da się ocenić")])}</fieldset>
<fieldset><legend>4. Zgadywane ramię</legend>{_radio(i, "ramie", [("ENF", "ENF"), ("kontrola", "kontrola")])}</fieldset>
<label>uwagi: <input type="text" data-f="uwagi" size="80"></label></div>""")
    return PAGE.format(title=title, n=len(items), instr=INSTR, cards="\n".join(cards), store=store)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=Path, required=True)
    ap.add_argument("--roots", nargs=2, required=True, help="on:katalog off:katalog")
    ap.add_argument("--m-key", type=Path)
    ap.add_argument("--m-root", type=Path)
    ap.add_argument("--m-rounds", type=Path, help="rounds.jsonl z M: bierzemy tylko rundy z wykonanym kodem (§3.1)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--retest", action="store_true")
    args = ap.parse_args()
    roots = {s.split(":", 1)[0]: Path(s.split(":", 1)[1]) for s in args.roots}
    rounds = [json.loads(l) for l in args.rounds.open(encoding="utf-8")]
    args.out.mkdir(parents=True, exist_ok=True)

    if args.retest:
        rng = random.Random(20261211)
        v1 = json.loads((args.out / "V1_klucz.json").read_text(encoding="utf-8"))
        idx = {(tuple(x["key"]), x["it"], x["tag"]): x for x in rounds}
        sel = []
        for arm in ("on", "off"):
            pool = sorted((k for k in v1 if k["zrodlo"] == "E" and k["ramie"] == arm), key=lambda k: k["id"])
            for k in rng.sample(pool, 15):
                sel.append(dict(idx[(tuple(k["key"]), k["it"], arm)], stratum=k["warstwa_czysto"], v1_id=k["id"]))
        src = [("E", x) for x in sel]
        name, title = "V1_powtorka", "V1 — powtórna ocena (30 rund)"
    else:
        rng = random.Random(20261207)
        src = [("E", x) for x in sample_e(rounds, rng)]
        mk = [r for r in json.loads(args.m_key.read_text(encoding="utf-8")) if r.get("ast") is not None]
        if args.m_rounds:
            ok = set()
            for l in args.m_rounds.open(encoding="utf-8"):
                x = json.loads(l)
                pl, cd, ds, rep_, dr = x["key"]
                ok.add((f"main/loops/{pl}/{cd}/r{rep_}_d{dr}/{ds}", x["it"], x["rev"]))
            mk = [r for r in mk if any((r["dir"].replace(p_, "main/"), r["it"], r["rev"]) in ok
                                       for p_ in ("main/", "main_north2/"))]
        src += [("M", r) for r in rng.sample(mk, 30)]
        name, title = "V1", "V1 — ślepa ocena rund (230), wersja 2"

    items, key = [], []
    for s, x in src:
        if s == "E":
            leader, new = load_pair(x, roots)
            meta = {"zrodlo": "E", "ramie": x["tag"], "key": x["key"], "it": x["it"], "rev": x["rev"],
                    "leader_it": x["leader_it"], "requested": x["requested"], "D": x["D"],
                    "clean_narrow": x["clean_narrow"], "clean_strict": x["clean_strict"],
                    "executed": x["executed"], "warstwa_czysto": x["stratum"], "v1_id": x.get("v1_id")}
        else:
            d = args.m_root / x["dir"]
            leader = (d / f"code_{x['leader']}.py").read_text(encoding="utf-8")
            new = (d / f"code_{x['it']}_{x['rev']}.py").read_text(encoding="utf-8")
            meta = {"zrodlo": "M", "dir": x["dir"], "it": x["it"], "rev": x["rev"], "leader": x["leader"],
                    "requested": x["req"], "D": x["ast"], "id_walidacji": x["id"]}
        items.append(make_item(meta["requested"], leader, new))
        key.append(meta)
    order = list(range(len(items)))
    rng.shuffle(order)
    ids = rng.sample(range(1000, 10000), len(items))
    pref = "P" if args.retest else "R"
    out_items, out_key = [], []
    for pos, j in enumerate(order):
        iid = f"{pref}{ids[pos]}"
        out_items.append(dict(items[j], id=iid))
        out_key.append(dict(key[j], id=iid, pozycja=pos))
    page = render(out_items, title, name + "_w2")
    (args.out / f"{name}_arkusz.html").write_text(page, encoding="utf-8")
    # pozycje bez klucza (dla oceny agentowej): identyfikator, zamówiona akcja, diff, pełny kod rundy
    (args.out / f"{name}_pozycje.json").write_text(json.dumps(
        [{"id": it["id"], "req": it["req"], "diff": it["diff"], "new": it["new"]} for it in out_items],
        ensure_ascii=False, indent=0), encoding="utf-8")
    if not args.retest:
        # podzbiór H dla autora (§13, 9.12): po 20 rund z każdej warstwy ramię × czysto, ziarno 20261213
        rh = random.Random(20261213)
        h_ids = set()
        for arm in ("on", "off"):
            for st in (True, False):
                pool = sorted(k["id"] for k in out_key if k["zrodlo"] == "E" and k["ramie"] == arm and k["warstwa_czysto"] == st)
                h_ids.update(rh.sample(pool, 20))
        h_items = [it for it in out_items if it["id"] in h_ids]          # kolejność jak w V1
        (args.out / "V1_H_arkusz.html").write_text(render(h_items, "V1 — ocena autora, podzbiór H (80 rund)", "V1_H"),
                                                     encoding="utf-8")
        (args.out / "V1_H_ids.json").write_text(json.dumps(sorted(h_ids)), encoding="utf-8")
    kj = json.dumps(out_key, ensure_ascii=False, indent=1)
    (args.out / f"{name}_klucz.json").write_text(kj, encoding="utf-8")
    print(json.dumps({"rund": len(out_items), "E": sum(k["zrodlo"] == "E" for k in out_key),
                      "M": sum(k["zrodlo"] == "M" for k in out_key),
                      "warstwy": {f"{a}|{s}": sum(1 for k in out_key if k.get("ramie") == a and k.get("warstwa_czysto") == s)
                                  for a in ("on", "off") for s in (True, False)},
                      "sha256_klucza": hashlib.sha256(kj.encode()).hexdigest(),
                      "sha256_arkusza": hashlib.sha256(page.encode()).hexdigest()}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
