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


def fp(p) -> str:
    """p z permutacji: przy dolnej granicy (1/(B+1)) piszemy ≤ 0.001."""
    return "--" if p is None else ("\\le 0.001" if p <= 0.0011 else f"= {p:.4f}" if p < 0.01 else f"= {p:.3f}")


def macro(key: str, value: str) -> str:
    return f"\\newcommand{{\\{key}}}{{{value}}}"


def numbers(a: dict) -> str:
    adh = a.get("adherence", {}).get("all", {})
    prim = a.get("primary", {})
    c = a.get("counts_complete", {})
    out = [macro("NumPlans", c.get("model_plans", "--")), macro("NumPlansOk", c.get("model_plans_ok", "--")),
           macro("NumPlansFailed", c["model_plans"] - c["model_plans_ok"] if "model_plans" in c else "--"),
           macro("NumRuns", c.get("loops", "--")), macro("NumControls", c.get("orders", "--")), macro("NumDatasets", len({d.split("__")[0] for d in a.get("complete_datasets", [])})),
           macro("NumSplits", len(a.get("complete_datasets", []))),
           macro("AdhRaw", f(adh.get("raw_rate"), pct=True)), macro("AdhOwn", f(adh.get("own"), pct=True)),
           macro("AdhChance", f(adh.get("chance"), pct=True)), macro("AdhLift", f(adh.get("lift"))),
           macro("AdhN", adh.get("n", "--")), macro("AdhP", fp(adh.get("p")))]
    sf = a.get("adherence_self_vs_foreign", {})
    for k, tag in (("all", "All"), ("scaler_ok", "Scaler"), ("drop_ok", "Drop"), ("algo_ok", "Algo")):
        for who, wt in (("self", "Self"), ("foreign", "Foreign")):
            out.append(macro(f"Adh{tag}{wt}", f(sf.get(f"{k}|{who}", {}).get("rate"), pct=True)))
    for k, tag in (("scaler_ok", "Scaler"), ("drop_ok", "Drop"), ("algo_ok", "Algo")):
        d = a.get("adherence", {}).get(k, {})
        out += [macro(f"Adh{tag}Own", f(d.get("own"), pct=True)), macro(f"Adh{tag}Chance", f(d.get("chance"), pct=True))]
    for k, tag in (("H1 wykonawca -> S0", "HOne"), ("H2 kod realizuje dostany plan", "HTwo")):
        out.append(macro(f"P{tag}", f((prim.get("p") or {}).get(k), 3)))
        out.append(macro(f"PHolm{tag}", fp((prim.get("holm") or {}).get(k))))
    h3 = a.get("h3_planner_quality", {})
    t = h3.get("test", {})
    out += [macro("HThreeRange", f(t.get("range"), 3)), macro("HThreeNull", f(t.get("null_mean"), 3)),
            macro("HThreeNullHi", f(t.get("null_p95"), 3)), macro("HThreeP", f(t.get("p"), 3))]
    for key, tag in (("excluding_plan_failures", "Ex"), ("survivors_only", "Surv")):
        t = h3.get(key, {})
        out += [macro(f"HThree{tag}Range", f(t.get("range"), 3)), macro(f"HThree{tag}NullHi", f(t.get("null_p95"), 3)),
                macro(f"HThree{tag}P", f(t.get("p"), 3)), macro(f"HThree{tag}Bases", t.get("bases", "--"))]
    dec = a.get("decomposition", {})
    for y, tag in (("s0", "SZero"), ("iter_ok", "Work"), ("bal_acc", "Bal")):
        d = dec.get(y, {})
        tot = sum(d.get(k, 0) for k in ("planner", "coder", "residual")) or None
        for k, kt in (("planner", "Plan"), ("coder", "Exec"), ("residual", "Res")):
            out.append(macro(f"Dec{tag}{kt}", f(d.get(k) / tot if tot and d.get(k) is not None else None, pct=True)))
    r = next(iter(a.get("reasoning", {}).values()), {})
    for y, tag in (("s0", "SZero"), ("iter_ok", "Work"), ("bal_acc", "Bal")):
        for role, rt in (("planner", "Plan"), ("coder", "Exec")):
            d = r.get(y, {}).get(role, {})
            out += [macro(f"R{rt}{tag}", f(d.get("diff"), 3)), macro(f"R{rt}{tag}P", f(d.get("p"), 2))]
    mix = a.get("mixing", {}).get("delta_probe", {})
    out += [macro("MixDiff", f(mix.get("diff"), 3)), macro("MixP", f(mix.get("p"), 3)),
            macro("MixPos", f"{mix.get('bases_positive', '--')}/{mix.get('bases', '--')}")]
    # treść planu w iteracji 0 (plan_content_it0, eksploracyjnie, dodane 5.12)
    pc = a.get("plan_content_it0", {})
    for y, tag in (("s0", "SZero"), ("s1", "SOne"), ("bal_acc_it0", "Bal")):
        t = pc.get("between_plans", {}).get(y, {})
        out += [macro(f"ItZero{tag}Range", f(t.get("range"), 3)), macro(f"ItZero{tag}NullHi", f(t.get("null_p95"), 3)),
                macro(f"ItZero{tag}P", f(t.get("p"), 2)), macro(f"ItZero{tag}Bases", t.get("bases", "--"))]
    for ctrl, ct in (("none", "None"), ("default", "Rule")):
        for y, tag in (("s1", "SOne"), ("bal_acc", "Bal")):
            d = pc.get(f"model_minus_{ctrl}", {}).get(y, {})
            out += [macro(f"ItZero{ct}{tag}Diff", f(d.get("diff"), 3)), macro(f"ItZero{ct}{tag}P", f(d.get("p"), 2)),
                    macro(f"ItZero{ct}{tag}Pos", f"{d.get('bases_positive', '--')}/{d.get('bases', '--')}")]
    mw = a.get("mixing", {}).get("iter_ok", {})
    out += [macro("MixWorkDiff", f(mw.get("diff"), 3)), macro("MixWorkP", f(mw.get("p"), 2)),
            macro("MixWorkPos", f"{mw.get('bases_positive', '--')}/{mw.get('bases', '--')}")]
    # test planisty tą samą statystyką co H1 (protokół §4), z porażkami planu i bez nich
    for y, tag in (("s0", "SZero"), ("iter_ok", "Work")):
        out += [macro(f"Plan{tag}P", f(a.get("factors", {}).get(y, {}).get("planner", {}).get("p"), 2)),
                macro(f"Plan{tag}ExP", f(a.get("factors_excluding_plan_failures", {}).get(y, {}).get("planner", {}).get("p"), 2))]
    lb = adh.get("lift_by_coder", {})
    out += [macro("AdhLiftMin", f(min(lb.values()) if lb else None)), macro("AdhLiftMax", f(max(lb.values()) if lb else None)),
            macro("AdhAllSelfN", sf.get("all|self", {}).get("n", "--")), macro("AdhAllForeignN", sf.get("all|foreign", {}).get("n", "--")),
            macro("NumViolations", a.get("violations", {}).get("true", "--"))]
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
    return ("\\begin{table}\\centering\\caption{" + caption + "}\\label{" + label + "}\n\\scriptsize\n\\resizebox{\\linewidth}{!}{\\begin{tabular}{l"
            + "c" * len(coders) + "}\n" + "\n".join(rows) + "\n\\end{tabular}}\n\\end{table}\n")


def adherence_table(a: dict) -> str:
    adh = a.get("adherence", {})
    rows = []
    for k, lab in (("scaler_ok", "scaler"), ("drop_ok", "dropped columns"), ("algo_ok", "first algorithm"), ("all", "all fields")):
        d = adh.get(k, {})
        rows.append(f"{lab} & {d.get('n', 0)} & {f(d.get('own'), pct=True)} & {f(d.get('chance'), pct=True)} & "
                    f"{f(d.get('lift'))} & ${fp(d.get('p')).replace('= ', '')}$ \\\\")
    return ("\\begin{table}\\centering\\caption{Does the executor's first code implement the plan it received? "
            "Informative draft--field cases only (plans differ in the field); chance = mean over the plans of all planners for "
            "the split, the received one included (conservative). $p$: 1000 permutations.}\\label{tab:adherence}\n\\scriptsize\n"
            "\\begin{tabular}{lrrrrr}\nfield & $n$ & own plan & chance & lift & $p$ \\\\ \\hline\n" + "\n".join(rows)
            + "\n\\end{tabular}\n\\end{table}\n")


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
        d = next((v for k, v in fl.items() if k.replace(":", "_").replace("-", "_").replace("+", "_") == c), {})
        sh = d.get("group_shares", {})
        g = lambda k: f(sh.get(k, 0 if sh else None), pct=True)
        cost = a.get("cost_per_successful_pipeline", {}).get(c, {}).get("seconds")
        rows.append(" & ".join([name(c), f"{cost / 60:.0f}" if cost else "--", f(d.get("repair_rate"), pct=True),
                                g("ok"), g("duplicate"), g("contract"), g("harness_rule"), g("execution")]) + " \\\\")
    return ("\\begin{table}\\centering\\caption{Executors (success rates with intervals: Fig.~\\ref{fig:results}b). min/pipe = loop wall-clock minutes per run with an "
            "evaluated pipeline (shared GPU). Right part, exploratory and defined after "
            "inspecting the data, pooled over execution attempts: repaired = iterations whose failed first attempt was fixed "
            "by a later attempt; outcome shares: ok, duplicate of earlier code, contract (no code, missing section markers), "
            "harness rule (static leakage check), execution (crash on a small sample, undefined names, syntax, timeout).}"
            "\\label{tab:executors}\n\\scriptsize\n\\setlength{\\tabcolsep}{3pt}\n"
            "\\resizebox{\\linewidth}{!}{\\begin{tabular}{lrrrrrrr}\nexecutor & min/pipe & repaired & ok & dup. & contract & rule & exec. "
            "\\\\ \\hline\n" + "\n".join(rows) + "\n\\end{tabular}}\n\\end{table}\n")


def sensitivity_numbers(a: dict, sens: dict | None, parser: dict | None = None, base: dict | None = None) -> str:
    """North z parserem sprzed poprawki (protokół §9 w. 4) obok tej samej rundy po poprawce; odzyski parsera na wykonawcę.

    Runda 2 szła już z nowym parserem, więc porównanie przed/po liczy się na rundzie 1: `sens` to analiza katalogu main
    ograniczona do rundy 1, `base` to analiza main_merged rundy 1 (domyślnie `a`, gdy jest tylko jedna runda)."""
    if base is None:
        if sens and len(a.get("complete_datasets", [])) > len(sens.get("complete_datasets", [])):
            raise SystemExit("analiza główna ma więcej podziałów niż wrażliwość: podaj --sensitivity-base z tej samej rundy")
        base = a
    if sens and sorted(sens.get("complete_datasets", [])) != sorted(base.get("complete_datasets", [])):
        raise SystemExit("--sensitivity i --sensitivity-base mają różne podziały")
    h1 = "H1 wykonawca -> S0"
    out = [macro("PHolmHOneOld", fp(((sens or {}).get("primary", {}).get("holm") or {}).get(h1))),
           macro("PHolmHOneNew", fp((base.get("primary", {}).get("holm") or {}).get(h1)))]
    rec = {k: v.get("recovered", 0) for k, v in (parser or {}).items()}
    north = next((v for k, v in rec.items() if k.startswith("north")), None)
    others = [v for k, v in rec.items() if not k.startswith("north")]
    out += [macro("ParserRecNorth", north if north is not None else "--"),
            macro("ParserErrNorth", next((v["parse_errors"] for k, v in (parser or {}).items() if k.startswith("north")), "--")),
            macro("ParserRecOthersMax", max(others) if others else "--")]
    for tag, src in (("Main", base), ("Old", sens or {})):
        for metric, m in (("s0", "SZero"), ("iter_ok", "Work")):
            v = next((x for c, x in coder_means(src, metric).items() if c.startswith("north")), None)
            out.append(macro(f"North{m}{tag}", f(v, pct=True)))
    return "\n".join(out) + "\n"


def results_figure(a: dict, path: Path) -> bool:
    """Rys. 2: (a) zgodność kodu z planem wobec poziomu przypadku, (b) wykonawcy: pierwsza próba i działające iteracje."""
    adh, ci = a.get("adherence", {}), a.get("coder_ci", {})
    fields_ok = all(adh.get(k, {}).get("own") is not None and adh.get(k, {}).get("chance") is not None
                    for k in ("scaler_ok", "drop_ok", "algo_ok"))
    ci_ok = all((v or {}).get("ci") and None not in v["ci"] and v.get("mean") is not None
                for m in ("s0", "iter_ok") for v in ci.get(m, {}).values())
    if not fields_ok or not ci_ok or not ci.get("iter_ok"):
        return False   # za mało danych (np. test na atrapach): rysunek pomijamy
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    blue, orange, ink, ink2 = "#257de0", "#f47230", "#191919", "#666666"
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": ink2, "axes.labelcolor": ink, "xtick.color": ink2,
                         "ytick.color": ink2, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.6, 2.6), gridspec_kw={"width_ratios": [1, 1.35]})
    fields = [("scaler_ok", "scaling"), ("drop_ok", "dropped\ncolumns"), ("algo_ok", "first\nalgorithm")]
    x, w = np.arange(len(fields)), 0.36
    own = [100 * adh[k]["own"] for k, _ in fields]
    ch = [100 * adh[k]["chance"] for k, _ in fields]
    ax1.bar(x - w / 2 - 0.01, own, w, color=blue, label="plan it received")
    ax1.bar(x + w / 2 + 0.01, ch, w, color="#b3b3b3", label="all planners' plans (chance)")
    for xi, v in zip(x - w / 2, own):
        ax1.text(xi, v + 2, f"{v:.0f}", ha="center", va="bottom", fontsize=7, color=ink)
    ax1.set_xticks(x, [l for _, l in fields])
    ax1.set_ylim(0, 108)
    ax1.set_yticks(range(0, 101, 20))
    ax1.set_ylabel("% of cases the code matches")
    ax1.yaxis.grid(True, color="#e6e6e6", lw=0.6)
    ax1.set_axisbelow(True)
    ax1.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=2, handlelength=1)
    ax1.set_title("(a) Does the code follow the plan?", fontsize=8, loc="left", color=ink)
    coders = sorted(ci["iter_ok"], key=lambda c: ci["iter_ok"][c]["mean"])
    y = np.arange(len(coders))
    for k, (metric, col, lab, dy) in enumerate((("s0", orange, "run's first script works", -0.13),
                                                ("iter_ok", blue, "rounds with working code", 0.13))):
        m = [100 * ci[metric][c]["mean"] for c in coders]
        lo = [100 * ci[metric][c]["ci"][0] for c in coders]
        hi = [100 * ci[metric][c]["ci"][1] for c in coders]
        ax2.hlines(y + dy, lo, hi, color=col, lw=2, alpha=0.45)
        ax2.plot(m, y + dy, "o", ms=5, color=col, mec="white", mew=1, label=lab)
    ax2.set_yticks(y, [name(c) for c in coders])
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("%  (dot: mean, line: bootstrap interval over datasets)", fontsize=7)
    ax2.xaxis.grid(True, color="#e6e6e6", lw=0.6)
    ax2.set_axisbelow(True)
    ax2.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=2, columnspacing=0.8, handlelength=1)
    ax2.set_title("(b) Executors", fontsize=8, loc="left", color=ink)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(path)
    plt.close(fig)
    return True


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
    ap.add_argument("--parser", type=Path, help="parser_recoveries.json")
    ap.add_argument("--sensitivity-base", type=Path, help="analysis.json main_merged z tej samej rundy co --sensitivity")
    args = ap.parse_args()
    a = json.loads(args.analysis.read_text(encoding="utf-8"))
    g = args.paper / "generated"
    g.mkdir(parents=True, exist_ok=True)
    sens = json.loads(args.sensitivity.read_text(encoding="utf-8")) if args.sensitivity else None
    parser = json.loads(args.parser.read_text(encoding="utf-8")) if args.parser else None
    base = json.loads(args.sensitivity_base.read_text(encoding="utf-8")) if args.sensitivity_base else None
    (g / "numbers.tex").write_text(numbers(a) + sensitivity_numbers(a, sens, parser, base), encoding="utf-8")
    (g / "tab_executors.tex").write_text(executor_table(a), encoding="utf-8")
    (g / "tab_pairs.tex").write_text(pair_table(a, "delta_probe", "Balanced accuracy on held-out data minus the "
                                                "LLM-free probe, per planner--executor pair (diagonal: one model in all roles). "
                                                "Runs without an evaluated pipeline score $1/K$.",
                                                "tab:pairs", False), encoding="utf-8")
    (g / "tab_adherence.tex").write_text(adherence_table(a), encoding="utf-8")
    heatmap(a, g / "fig_pairs.pdf")
    results_figure(a, g / "fig_results.pdf")
    args.md.write_text(markdown(a), encoding="utf-8")
    print("zapisano", g, args.md)


if __name__ == "__main__":
    main()
