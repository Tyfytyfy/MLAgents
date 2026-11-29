"""Tabele, rysunek i makra liczb do artykułu z analysis.json. Żadnej liczby w tekście nie wpisujemy ręcznie.

    python -m experiments.worldcist.report --analysis O/analysis.json --paper docs/worldcist/paper --md docs/worldcist/wyniki.md
"""

import argparse
import json
from pathlib import Path

LABEL = {"qwen3.8_27b_think": "Qwen3.8-27B (think)", "qwen3.5_9b_think": "Qwen3.5-9B (think)", "qwen3.8_27b": "Qwen3.8-27B", "devstral_small_2": "Devstral-S-2", "devstral_small_2_latest": "Devstral-S-2",
         "north_mini_code_1.0": "North-Mini-Code", "north_mini_code_1.0_latest": "North-Mini-Code",
         "qwen3.5_9b": "Qwen3.5-9B", "none": "no plan", "default": "rule plan"}


def name(m: str) -> str:
    return LABEL.get(m, m.replace("_", "-"))


def f(x, d=2, pct=False):
    if x is None:
        return "--"
    return f"{100 * x:.0f}\\%" if pct else f"{x:.{d}f}"


def macro(key: str, value: str) -> str:
    return f"\\newcommand{{\\{key}}}{{{value}}}"


def numbers(a: dict) -> str:
    adh = a.get("adherence", {}).get("all", {})
    prim = a.get("primary", {})
    c = a.get("counts", {})
    out = [macro("NumPlans", c.get("plans", "--")), macro("NumRuns", c.get("loops", "--")),
           macro("NumControls", c.get("orders", "--")), macro("NumDatasets", len({d.split("__")[0] for d in a.get("complete_datasets", [])})),
           macro("NumSplits", len(a.get("complete_datasets", []))),
           macro("AdhRaw", f(adh.get("raw_rate"), pct=True)), macro("AdhOwn", f(adh.get("own"), pct=True)),
           macro("AdhChance", f(adh.get("chance"), pct=True)), macro("AdhLift", f(adh.get("lift"))),
           macro("AdhN", adh.get("n", "--")), macro("AdhP", f(adh.get("p"), 3))]
    for k, tag in (("H1 wykonawca -> S0", "HOne"), ("H2 kod realizuje dostany plan", "HTwo")):
        out.append(macro(f"P{tag}", f((prim.get("p") or {}).get(k), 3)))
        out.append(macro(f"PHolm{tag}", f((prim.get("holm") or {}).get(k), 3)))
    h3 = a.get("h3_planner_quality", {})
    t = h3.get("test", {})
    out += [macro("HThreeRange", f(t.get("range"), 3)), macro("HThreeNull", f(t.get("null_mean"), 3)),
            macro("HThreeNullHi", f(t.get("null_p95"), 3)), macro("HThreeP", f(t.get("p"), 3))]
    mix = a.get("mixing", {}).get("delta_probe", {})
    out += [macro("MixDiff", f(mix.get("diff"), 3)), macro("MixP", f(mix.get("p"), 3)),
            macro("MixPos", f"{mix.get('bases_positive', '--')}/{mix.get('bases', '--')}")]
    return "\n".join(out) + "\n"


def pair_table(a: dict, metric: str, caption: str, label: str, pct: bool) -> str:
    pairs = a.get("pairs", {})
    planners = sorted({k.split("|")[0] for k in pairs})
    coders = sorted({k.split("|")[1] for k in pairs})
    rows = [" & ".join(["planner $\\downarrow$ / executor $\\rightarrow$"] + [name(c) for c in coders]) + " \\\\ \\hline"]
    for p in planners:
        cells = []
        for c in coders:
            v = f(pairs.get(f"{p}|{c}", {}).get(metric), 3, pct)
            cells.append(f"\\textbf{{{v}}}" if p == c else v)
        rows.append(" & ".join([name(p)] + cells) + " \\\\")
    return ("\\begin{table}\\centering\\caption{" + caption + "}\\label{" + label + "}\n\\scriptsize\n\\begin{tabular}{l"
            + "c" * len(coders) + "}\n" + "\n".join(rows) + "\n\\end{tabular}\n\\end{table}\n")


def adherence_table(a: dict) -> str:
    adh = a.get("adherence", {})
    rows = []
    for k, lab in (("scaler_ok", "scaler"), ("drop_ok", "dropped columns"), ("algo_ok", "first algorithm"), ("all", "all fields")):
        d = adh.get(k, {})
        rows.append(f"{lab} & {d.get('n', 0)} & {f(d.get('own'), pct=True)} & {f(d.get('chance'), pct=True)} & "
                    f"{f(d.get('lift'))} & {f(d.get('p'), 3)} \\\\")
    return ("\\begin{table}\\centering\\caption{Does the executor's first code implement the plan it received? "
            "Informative cases only (plans differ in the field).}\\label{tab:adherence}\n\\scriptsize\n"
            "\\begin{tabular}{lrrrrr}\nfield & $n$ & own plan & chance & lift & $p$ \\\\ \\hline\n" + "\n".join(rows)
            + "\n\\end{tabular}\n\\end{table}\n")


CAT = (("smoke_run", "smoke"), ("undefined_names", "undef."), ("leakage_static", "leak"), ("section_markers", "markers"))


def coder_means(a: dict, metric: str) -> dict:
    """Średnia wykonawcy po planistach-modelach (komórki par; kontrole bez LLM pominięte)."""
    acc = {}
    for k, v in a.get("pairs", {}).items():
        p, c = k.split("|")
        if p not in ("none", "default") and v.get(metric) is not None:
            acc.setdefault(c, []).append(v[metric])
    return {c: sum(x) / len(x) for c, x in acc.items()}


def executor_table(a: dict) -> str:
    """Wykonawcy: sukces, naprawa przez debuggera, rozkład porażek prób wykonania (eksploracyjnie)."""
    s0, it, fl = coder_means(a, "s0"), coder_means(a, "iter_ok"), a.get("failures", {})
    rows = []
    for c in sorted(s0, key=lambda c: -it.get(c, 0)):
        d = fl.get(c, {}) or fl.get(c.replace("_think", "+think"), {})
        d = d or next((v for k, v in fl.items() if k.replace(":", "_").replace("-", "_").replace("+", "_") == c), {})
        sh = d.get("shares", {})
        rows.append(" & ".join([name(c), f(s0.get(c), pct=True), f(it.get(c), pct=True), f(d.get("repair_rate"), pct=True),
                                f(sh.get("ok", 0 if sh else None), pct=True)] + [f(sh.get(k, 0 if sh else None), pct=True) for k, _ in CAT]) + " \\\\")
    return ("\\begin{table}\\centering\\caption{Executors, averaged over the five model planners. S0: first attempt scores; "
            "working: share of iterations with working code; repaired: iterations whose failed first attempt the debugger fixed; "
            "right: outcome shares of all execution attempts (smoke: crash on a small sample; undef.: undefined names; "
            "leak: static leakage check; markers: missing section markers). Exploratory.}\\label{tab:executors}\n\\scriptsize\n"
            "\\begin{tabular}{lrrrrrrrr}\nexecutor & S0 & working & repaired & ok & " + " & ".join(l for _, l in CAT)
            + " \\\\ \\hline\n" + "\n".join(rows) + "\n\\end{tabular}\n\\end{table}\n")


def sensitivity_numbers(a: dict, sens: dict | None) -> str:
    """North z parserem sprzed poprawki (protokół §9 w. 4) obok analizy głównej."""
    out = []
    for tag, src in (("Main", a), ("Old", sens or {})):
        for metric, m in (("s0", "SZero"), ("iter_ok", "Work")):
            v = next((x for c, x in coder_means(src, metric).items() if c.startswith("north")), None)
            out.append(macro(f"North{m}{tag}", f(v, pct=True)))
    return "\n".join(out) + "\n"


def heatmap(a: dict, path: Path) -> bool:
    pairs = a.get("pairs", {})
    if not pairs:
        return False
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    planners = sorted({k.split("|")[0] for k in pairs})
    coders = sorted({k.split("|")[1] for k in pairs})
    val = lambda d: np.nan if d.get("iter_ok") is None else d["iter_ok"]
    M = np.array([[val(pairs.get(f"{p}|{c}", {})) for c in coders] for p in planners], dtype=float)
    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    im = ax.imshow(M, vmin=0, vmax=1, cmap="viridis")
    ax.set_xticks(range(len(coders)), [name(c) for c in coders], rotation=40, ha="right", fontsize=7)
    ax.set_yticks(range(len(planners)), [name(p) for p in planners], fontsize=7)
    ax.set_xlabel("executor", fontsize=8)
    ax.set_ylabel("planner", fontsize=8)
    for i in range(len(planners)):
        for j in range(len(coders)):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if M[i, j] < 0.6 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, label="iterations with working code")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


def markdown(a: dict) -> str:
    adh = a.get("adherence", {}).get("all", {})
    lines = ["# Wyniki WorldCIST'27 (wygenerowane, nie edytować ręcznie)", "",
             f"Plany: {a.get('counts', {}).get('plans')}, przebiegi: {a.get('counts', {}).get('loops')}, "
             f"kontrole: {a.get('counts', {}).get('orders')}; komplet zbiorów: {a.get('complete_datasets')}; "
             f"niepełne: {a.get('dropped_datasets')}.", "",
             "## Testy główne", "", "| hipoteza | p | p (Holm) |", "|---|---|---|"]
    for k, p in (a.get("primary", {}).get("p") or {}).items():
        lines.append(f"| {k} | {f(p, 3)} | {f(a['primary']['holm'].get(k), 3)} |")
    lines += ["", "## Zgodność z planem", "",
              f"surowa {f(adh.get('raw_rate'), 3)}; przypadki informatywne n = {adh.get('n')}: własny plan {f(adh.get('own'), 3)}, "
              f"przypadek {f(adh.get('chance'), 3)}, nadwyżka {f(adh.get('lift'), 3)} (p = {f(adh.get('p'), 3)}).", "",
              "## Pary (planista|wykonawca)", "", "| para | S0 | iter_ok | S2 | S3 | Δ sonda |", "|---|---|---|---|---|---|"]
    for k, v in sorted(a.get("pairs", {}).items()):
        lines.append(f"| {k} | {f(v.get('s0'))} | {f(v.get('iter_ok'))} | {f(v.get('s2'))} | {f(v.get('s3'))} | {f(v.get('delta_probe'), 3)} |")
    lines += ["", "## Porażki planów i awarie ról", "", f"plany: {a.get('plan_failures')}", f"przebiegi: {a.get('crashes')}",
              f"holdout: {a.get('holdout_categories')}; naruszenia: {a.get('violations')}"]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", type=Path, required=True)
    ap.add_argument("--paper", type=Path, required=True)
    ap.add_argument("--md", type=Path, required=True)
    ap.add_argument("--sensitivity", type=Path, help="analysis.json katalogu main (North ze starym parserem)")
    args = ap.parse_args()
    a = json.loads(args.analysis.read_text(encoding="utf-8"))
    g = args.paper / "generated"
    g.mkdir(parents=True, exist_ok=True)
    sens = json.loads(args.sensitivity.read_text(encoding="utf-8")) if args.sensitivity else None
    (g / "numbers.tex").write_text(numbers(a) + sensitivity_numbers(a, sens), encoding="utf-8")
    (g / "tab_executors.tex").write_text(executor_table(a), encoding="utf-8")
    (g / "tab_pairs.tex").write_text(pair_table(a, "delta_probe", "Balanced accuracy on held-out data minus the "
                                                "LLM-free probe, per planner--executor pair (diagonal: one model in all roles). "
                                                "Runs without an evaluated pipeline score $1/K$.",
                                                "tab:pairs", False), encoding="utf-8")
    (g / "tab_adherence.tex").write_text(adherence_table(a), encoding="utf-8")
    heatmap(a, g / "fig_pairs.pdf")
    args.md.write_text(markdown(a), encoding="utf-8")
    print("zapisano", g, args.md)


if __name__ == "__main__":
    main()
