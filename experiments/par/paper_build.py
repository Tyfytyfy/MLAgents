"""Liczby, tabele i rysunki artykułu PAR z wyników w results/par/analysis.

Wynik trafia do repozytorium rękopisu (domyślnie ../ml-agents-par, zmienna PAR_PAPER_DIR):
  generated/numbers.tex   makra z liczbami (przecinek dziesiętny, jak w polskim tekście)
  generated/numbers_en.tex te same makra w zapisie angielskim (kropka, „pp”)
  generated/tab_p4.tex    tabela P4 (wierność według akcji), tytuł PL i EN
  rysunki/rys2_p4.{pdf,png}, rysunki/rys3_e1.{pdf,png}
    PDF do kompilacji, PNG 300 dpi (>= 1000 px szerokości) do wysłania redakcji jako osobne pliki.

Numer w nazwie pliku = numer rysunku w tekście (wymóg PAR). Rys. 1 to schemat blokowy w TikZ
(rysunki/rys1_schemat.tex), nie generuje go ten skrypt.

Uruchomienie z katalogu repozytorium:
    python -m experiments.par.paper_build
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "results" / "par" / "analysis"
# Rękopis to osobne repozytorium (github.com/michalmadera/ml-agents-par, synchronizowane z Overleafem),
# domyślnie obok tego repozytorium; inną ścieżkę podaje zmienna PAR_PAPER_DIR.
OUT = Path(os.environ.get("PAR_PAPER_DIR", ROOT.parent / "ml-agents-par"))
GEN = OUT / "generated"
FIG = OUT / "rysunki"

SERIES = "#257de0"  # slot 1 palety dataviz; jedna seria = jeden kolor
MUTED = "#9c9c9c"
TEXT = "#191919"

AKCJE_PL_EN = {
    "ALGORITHM_SELECTION": ("wybór algorytmu", "algorithm selection"),
    "HYPERPARAMETERS": ("hiperparametry", "hyperparameters"),
    "class_balancing": ("równoważenie klas", "class balancing"),
    "decision_rule": ("reguła decyzyjna", "decision rule"),
    "derived_features": ("cechy pochodne", "derived features"),
    "encoding_method": ("kodowanie cech", "feature encoding"),
    "ensemble": ("zespół modeli", "ensemble"),
    "feature_selection": ("selekcja cech", "feature selection"),
    "scaling_method": ("skalowanie", "scaling"),
}


def load(rel: str) -> dict:
    return json.loads((SRC / rel).read_text(encoding="utf-8"))


# ---------- formatowanie: polski (numbers.tex) albo angielski (numbers_en.tex) zapis liczb ----------

LANG = "pl"


def num(x: float, nd: int = 2) -> str:
    """Liczba z przecinkiem (pl) albo kropką (en) dziesiętną; minus jako znak matematyczny."""
    s = f"{x:.{nd}f}"
    if LANG == "pl":
        s = s.replace(".", "{,}")
    return s.replace("-", "$-$") if x < 0 else s


def sep() -> str:
    """Separator granic przedziału: średnik przy przecinku dziesiętnym (pl), przecinek przy kropce (en)."""
    return "; " if LANG == "pl" else ", "


def unit_pp() -> str:
    return "~p.p." if LANG == "pl" else "~pp"


def pct(x: float, nd: int = 0) -> str:
    return num(100 * x, nd) + ("\\,\\%" if LANG == "pl" else "\\%")


def pp(x: float, nd: int = 1, sign: bool = True) -> str:
    v = 100 * x
    s = num(v, nd)
    if sign and v > 0:
        s = "+" + s
    return s + unit_pp()


def ci_pp(lo_hi, nd: int = 1) -> str:
    lo, hi = lo_hi
    return f"[{num(100 * lo, nd)}{sep()}{num(100 * hi, nd)}]" + unit_pp()


def ci(lo_hi, nd: int = 2) -> str:
    lo, hi = lo_hi
    return f"[{num(lo, nd)}{sep()}{num(hi, nd)}]"


def pval(p: float) -> str:
    """p z permutacji: najmniejsze osiągalne to 1/10001, więc < 0,001 zamiast zera."""
    if p < 0.001:
        return "< " + num(0.001, 3)
    if p < 0.01:
        return "= " + num(p, 4)
    return "= " + num(p, 3)


# ---------- makra ----------

def numbers() -> dict[str, str]:
    A = load("E/stats_A.json")["A"]
    B = load("R/stats_B.json")["B"]
    ii = load("E1_ii.json")
    ex = load("extra.json")
    pw = load("power_p234.json")
    m: dict[str, str] = {}

    # V1: walidacja oceny agentowej na podzbiorze H (autor)
    k = ii["kappa_autor_agent_H"]
    m["VOneN"] = str(k["n"])
    m["VOneAgree"] = pct(k["zgodnosc"], 1)
    m["VOneKappa"] = num(k["kappa"], 3)
    m["VOneKappaCI"] = ci(k["ci95"])

    # E1 (i): detektor, 54 pary
    m["EPairs"] = str(A["pary"])
    for key, name in [("E1_clean_narrow", "Narrow"), ("E1_clean_strict", "Strict"), ("E1_executed", "Exec")]:
        e = A[key]
        m[f"EOne{name}Diff"] = pp(e["srednia_roznica"])
        m[f"EOne{name}CI"] = ci_pp(e["t95"])
        m[f"EOne{name}Low"] = pp(e["dolna_t95_jednostronna"], sign=False)
        m[f"EOne{name}P"] = pval(e["p_signflip"])
        m[f"EOne{name}SetsP"] = pval(e["zbiory"]["p_zmiana_znakow_srednich_dokladny"])
    m["EOnePairs"] = str(A["E1_clean_narrow"]["n_par"])
    m["EOneExcluded"] = str(A["E1_clean_narrow"]["wylaczone_pary"])

    # E1 (ii): warunek trafności (oceny agenta), wrażliwość na ocenach autora
    g = ii["E1_ii_glowna_agent_E"]
    m["EOneiiDiff"] = pp(g["roznica_p_kor"])
    m["EOneiiLow"] = pp(g["dolna_granica_1s_95"], sign=False)
    m["EOneiiPkorEnf"] = num(g["ramiona"]["ENF"]["p_kor"], 3)
    m["EOneiiPkorCtl"] = num(g["ramiona"]["kontrola"]["p_kor"], 3)
    h = ii["E1_ii_wrazliwosc_autor_H"]
    m["EOneiiHDiff"] = pp(h["roznica_p_kor"])
    m["EOneiiHLow"] = pp(h["dolna_granica_1s_95"], sign=False)
    # PPV i NPV detektora (czysto, wąsko) w ramionach: ocena agenta na E (główna) i autora na H (wrażliwość)
    for src, tag in ((g, "Agent"), (h, "Author")):
        for arm, at in (("ENF", "Enf"), ("kontrola", "Ctl")):
            m[f"VOne{tag}PPV{at}"] = num(src["ramiona"][arm]["PPV"], 2)
            m[f"VOne{tag}NPV{at}"] = num(src["ramiona"][arm]["NPV"], 2)
    m["EOneiiBoot"] = f"{g['bootstrap_B']:,}".replace(",", "\\," if LANG == "pl" else ",")
    # ślepota: zgadywanie ramienia po ocenie
    for key, tag in (("zgadywanie_ramienia_autor_H", "Author"), ("zgadywanie_ramienia_agent_E", "Agent")):
        z = ii[key]
        m[f"VOneGuess{tag}"] = f"{z['trafne']}"
        m[f"VOneGuess{tag}N"] = f"{z['n']}"
        m[f"VOneGuess{tag}P"] = pval(z["p_dwumianowy"])

    # E3: dostępność (opisowo, bo E1 nie odrzuciło H0: bramkowanie §5.1)
    e3 = A["E3"]
    m["EThreeDiff"] = pp(e3["srednia_roznica"])
    m["EThreeCI"] = ci_pp(e3["t95"])
    m["EThreeP"] = pval(e3["p_signflip_margines_0.10"])
    m["EThreeOn"] = num(e3["iter_ok17_on"], 3)
    m["EThreeOff"] = num(e3["iter_ok17_off"], 3)

    # E4: holdout
    h4 = ex["E4_holdout"]
    m["EFourPairs"] = str(h4["n_par"])
    m["EFourAccDiff"] = pp(h4["accuracy"]["srednia_roznica"])
    m["EFourAccCI"] = ci_pp(h4["accuracy"]["t95"])

    # Rodzina B na R (losowania 1–3)
    p2 = B["P2"]
    m["PTwoN"] = str(p2["n"])
    m["PTwoSlope"] = pp(p2["srednie_b"]) + ("/rundę" if LANG == "pl" else " per round")
    m["PTwoCI"] = ci_pp(p2["t95"])
    m["PTwoP"] = pval(p2["p_signflip"])
    p3 = B["P3"]
    m["PThreeN"] = str(p3["n"])
    m["PThreeS"] = str(p3["S"])
    m["PThreeEzero"] = num(p3["E0_S"], 1)
    m["PThreeExcess"] = num(p3["nadwyzka_na_przebieg"], 2)
    m["PThreeP"] = pval(p3["p"])
    p4 = B["P4"]
    m["PFourRounds"] = str(p4["n_rund"])
    m["PFourActions"] = str(p4["akcje"])
    m["PFourG"] = num(p4["G"], 1)
    m["PFourP"] = pval(p4["p"])
    m["PowerPFour"] = num(pw["P4"]["moc"]["q=0.0"], 2)

    # A1: łańcuch Markowa rund (M)
    a1 = ex["A1_M"]
    m["AOneRuns"] = str(a1["przebiegi"])
    m["AOneA"] = num(a1["a_P(nie->dziala)"], 2)
    m["AOneB"] = num(a1["b_P(dziala->nie)"], 2)
    m["AOneMTTF"] = num(a1["MTTF_rund"], 1)
    m["AOneMTTR"] = num(a1["MTTR_rund"], 1)

    # M3: budżet niepewności E1 (ii) i moc warunku trafności (E1_budget.json, e1_budget.py)
    bu = load("E1_budget.json")
    sk = {c["skladowa"]: c for c in bu["skladowe_bootstrap"]}
    m["BudgetShareVOne"] = pct(sum(c["udzial"] for k, c in sk.items() if not k.startswith("przebiegi")), 0)
    m["BudgetShareRuns"] = pct(sk["przebiegi (p̂, oba ramiona)"]["udzial"], 0)
    m["BudgetU"] = num(bu["u_bootstrap_pelny"], 3)
    mo = bu["moc"]
    m["BudgetPowerNow"] = num(mo["obecna"], 2)
    m["BudgetPowerMax"] = num(mo["moc_max_przy_54_parach_(V1_bez_bledu)"], 2)
    m["BudgetPairsFourHundred"] = str(mo["min_par_dla_mocy_0.8_wg_n_warstwa"]["400"])
    m["BudgetPairsPerfect"] = str(mo["min_par_dla_mocy_0.8_wg_n_warstwa"]["bez_bledu_V1"])

    # R1: zgodność rankingu modeli między losowaniami
    m["ROneW"] = num(ex["R1"]["W_Kendalla_iter_ok17"]["W"], 2)
    return m


def write_numbers(m: dict[str, str], name: str = "numbers.tex") -> None:
    lines = [
        "% WYGENEROWANE: python -m experiments.par.paper_build. Nie edytować ręcznie.",
        "% Źródło: results/par/analysis (E/stats_A.json, R/stats_B.json, E1_ii.json, extra.json, power_p234.json).",
    ]
    for k, v in m.items():
        lines.append(f"\\newcommand{{\\{k}}}{{\\ensuremath{{{v}}}}}" if v.startswith(("<", "=")) else f"\\newcommand{{\\{k}}}{{{v}}}")
    (GEN / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------- tabela P4 ----------

def p4_rows():
    wg = load("R/stats_B.json")["B"]["P4"]["wg_akcji"]
    return sorted(wg.items(), key=lambda kv: kv[1]["wykonana"], reverse=True)


def write_tab_p4() -> None:
    rows = p4_rows()
    body = []
    for key, r in rows:
        pl, en = AKCJE_PL_EN[key]
        lo, hi = r["wilson"]
        body.append(
            f"{pl} / \\textit{{{en}}} & {r['n']} & {num(100 * r['wykonana'], 0)} & "
            f"[{num(100 * lo, 0)}; {num(100 * hi, 0)}] \\\\"
        )
    tex = r"""% WYGENEROWANE: python -m experiments.par.paper_build. Nie edytować ręcznie.
\begin{table}[htb]
  \podpistab{Wierność według zamówionej akcji (R, losowania 1--3): odsetek rund, w których akcja została wykonana, z~przedziałem Wilsona 95\,\%}%
            {Fidelity by requested action (R, draws 1--3): share of rounds in which the action was executed, with 95\,\% Wilson interval}
  \label{tab:p4}
  \centering\small
  \begin{tabular}{lrrr}
    \toprule
    Akcja / \textit{Action} & $n$ & wykonana [\%] / \textit{executed} & 95\,\% CI \\
    \midrule
""" + "\n".join("    " + b for b in body) + r"""
    \bottomrule
  \end{tabular}
\end{table}
"""
    (GEN / "tab_p4.tex").write_text(tex, encoding="utf-8")


# ---------- tabela budżetu niepewności E1 (ii) (Recenzja-1, M3) ----------

def write_tab_budget_en() -> None:
    """Tabela do main-par-test.tex (tekst angielski: podpis EN, potem PL); liczby z E1_budget.json."""
    global LANG
    old, LANG = LANG, "en"
    bu = load("E1_budget.json")
    gum = {c["skladowa"]: c for c in bu["gum_pierwszy_rzad"]}
    sk = {c["skladowa"]: c for c in bu["skladowe_bootstrap"]}
    rows = [("PPV, ENF", "PPV, \\ENF{}"), ("NPV, ENF", "NPV, \\ENF{}"),
            ("PPV, kontrola", "PPV, control"), ("NPV, kontrola", "NPV, control")]
    body = []
    for key, lab in rows:
        g = gum[key]
        body.append(f"{lab} & {num(g['x'], 2)} & {num(g['u'], 3)} & {num(g['c'], 2)} & "
                    f"{num(sk[key]['u'], 3)} & {num(100 * sk[key]['udzial'], 0)} \\\\")
    r = sk["przebiegi (p̂, oba ramiona)"]
    body.append(f"runs ($\\hat p$, both arms) & -- & -- & -- & {num(r['u'], 3)} & {num(100 * r['udzial'], 0)} \\\\")
    tex = r"""% WYGENEROWANE: python -m experiments.par.paper_build (z results/par/analysis/E1_budget.json). Nie edytować ręcznie.
\begin{table}[htb]
  \podpistab{Uncertainty budget of $\Delta = p_{\mathrm{cor}}(\ENF) - p_{\mathrm{cor}}(\text{control})$: estimate $x$,
             standard uncertainty $u(x)$, sensitivity coefficient $c$, contribution $u_i(\Delta)$ and share of
             variance (bootstrap of one component at a time)}%
            {Budżet niepewności $\Delta$: estymata $x$, niepewność standardowa $u(x)$, współczynnik wrażliwości
             $c$, wkład $u_i(\Delta)$ i~udział w~wariancji (bootstrap jednej składowej)}
  \label{tab:budzet}
  \centering\small
  \begin{adjustbox}{max width=\columnwidth}
  \begin{tabular}{lrrrrr}
    \toprule
    Component & $x$ & $u(x)$ & $c$ & $u_i(\Delta)$ & share [\%] \\
    \midrule
""" + "\n".join("    " + b for b in body) + r"""
    \midrule
    $\Delta$ (joint bootstrap) & """ + num(bu["delta_p_kor"], 3) + " & " + num(bu["u_bootstrap_pelny"], 3) + r""" & & & 100 \\
    \bottomrule
  \end{tabular}
  \end{adjustbox}
\end{table}
"""
    (GEN / "tab_budzet_en.tex").write_text(tex, encoding="utf-8")
    LANG = old


# ---------- rysunki ----------

def style(ax) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=TEXT, labelsize=8)
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)


def save(fig, stem: str) -> None:
    # bez daty utworzenia w metadanych: ponowne generowanie bez zmian w danych nie zmienia plików
    fig.savefig(FIG / f"{stem}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(FIG / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_p4() -> None:
    rows = list(reversed(p4_rows()))
    labels = [AKCJE_PL_EN[k][1] for k, _ in rows]   # rysunki tylko po angielsku (tekst główny EN)
    y = range(len(rows))
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    for i, (_, r) in enumerate(rows):
        lo, hi = r["wilson"]
        ax.plot([100 * lo, 100 * hi], [i, i], color=SERIES, linewidth=2, solid_capstyle="round")
        ax.plot(100 * r["wykonana"], i, "o", color=SERIES, markersize=6,
                markeredgecolor="white", markeredgewidth=1.5)
        ax.text(101, i, f"n = {r['n']}", va="center", fontsize=7, color="#666666")
    ax.set_yticks(list(y), labels, fontsize=8)
    ax.set_xlim(30, 108)
    ax.set_xlabel("action executed [%]", fontsize=8, color=TEXT)
    style(ax)
    save(fig, "rys2_p4")


def fig_e1() -> None:
    A = load("E/stats_A.json")["A"]
    meas = [
        ("E1_executed", "executed"),
        ("E1_clean_strict", "clean, strict"),
        ("E1_clean_narrow", "clean, narrow"),
    ]
    fig, ax = plt.subplots(figsize=(5.2, 2.4))
    ax.axvline(0, color=MUTED, linewidth=1)
    for i, (key, _) in enumerate(meas):
        e = A[key]
        sets = list(e["zbiory"]["srednie"].values())
        ax.plot([100 * v for v in sets], [i + 0.22] * len(sets), "o", color=MUTED, markersize=4, alpha=0.9)
        lo, hi = e["t95"]
        ax.plot([100 * lo, 100 * hi], [i, i], color=SERIES, linewidth=2, solid_capstyle="round")
        ax.plot(100 * e["srednia_roznica"], i, "o", color=SERIES, markersize=7,
                markeredgecolor="white", markeredgewidth=1.5)
    ax.set_yticks(range(len(meas)), [lab for _, lab in meas], fontsize=8)
    ax.set_ylim(-0.5, len(meas) - 0.3)
    ax.set_xlabel("ENF $-$ control difference [pp]", fontsize=8, color=TEXT)
    style(ax)
    save(fig, "rys3_e1")


def flow_counts() -> dict:
    """Przepływ kluczy, przebiegów i rund E w obu ramionach (Recenzja-1, M4: diagram w stylu CONSORT).

    Liczone z E/runs.jsonl i E/rounds.jsonl tak samo jak w analyze_par.py: runda mierzona = runda 1–7 z zamówioną
    akcją, liderem i wykonanym kodem; analizowana = mierzona z D != None; E1 = pary z >= 1 rundą analizowaną w obu
    ramionach. Sprawdzane względem stats_A.json (assert), żeby rysunek nie rozjechał się z tekstem.
    """
    runs = [json.loads(l) for l in (SRC / "E" / "runs.jsonl").open(encoding="utf-8")]
    rounds = [json.loads(l) for l in (SRC / "E" / "rounds.jsonl").open(encoding="utf-8")]
    A = load("E/stats_A.json")["A"]
    pk = lambda r: (r["coder"], r["dataset"], r["draw"])
    f: dict = {"keys_all": len({pk(r) for r in runs}),
               "keys_plan_failed": len({pk(r) for r in runs if r["plan_failed"]})}
    for tag in ("on", "off"):
        R = [r for r in runs if r["tag"] == tag and not r["plan_failed"]]
        xs = [x for x in rounds if x["tag"] == tag]
        f[tag] = {"runs": len(R), "rounds17": 7 * len(R),
                  "no_leader": sum(r["rounds_no_leader"] for r in R),
                  "no_exec": sum(r["rounds_no_exec"] for r in R),
                  "missing": sum(r["rounds_missing_file"] for r in R),
                  "measured": len(xs), "d_none": sum(x["D"] is None for x in xs)}
        f[tag]["analysed"] = f[tag]["measured"] - f[tag]["d_none"]
        assert f[tag]["rounds17"] - f[tag]["no_leader"] - f[tag]["no_exec"] - f[tag]["missing"] == f[tag]["measured"]
        assert f[tag]["measured"] == A[f"rundy_{tag}"]["n"] and f[tag]["d_none"] == A[f"rundy_{tag}"]["D_None"]
    # etykiety rysunku wpisane słownie: sprawdzamy, że nadal opisują dane
    assert all(r["coder"].startswith("north") for r in runs if r["plan_failed"])            # „North plan failed”
    assert all(r["rounds_no_exec"] == len(r["dup_only"]) for r in runs if not r["plan_failed"])  # „duplicate only”
    f["keys"] = f["keys_all"] - f["keys_plan_failed"]
    assert f["keys"] == A["pary"]
    f["e1_pairs"] = A["E1_clean_narrow"]["n_par"]
    f["e1_excluded"] = A["E1_clean_narrow"]["wylaczone_pary"]
    Rk = {(r["tag"], pk(r)): r for r in runs if not r["plan_failed"]}
    pairs = [k for t, k in Rk if t == "on"]
    f["cv_pairs"] = sum(1 for k in pairs if Rk[("on", k)]["cv_accuracy"] is not None
                        and Rk[("off", k)]["cv_accuracy"] is not None)
    f["holdout_pairs"] = load("extra.json")["E4_holdout"]["n_par"]
    excl = [k for k in pairs
            if not any(x["D"] is not None for x in rounds if x["tag"] == "on" and pk(x) == k)
            or not any(x["D"] is not None for x in rounds if x["tag"] == "off" and pk(x) == k)]
    assert len(excl) == f["e1_excluded"] and all(k[0].startswith("north") for k in excl)       # „North pairs”
    e5 = A["E5"]
    wg, zodrz = e5["rundy_wg_wyniku"], e5["rundy_z_odrzuceniem_wg_wyniku"]
    f["enf"] = {"first": wg.get("przyjety_po_0_odrzuceniach", 0), "after1": wg.get("przyjety_po_1_odrzuceniach", 0),
                "after2": wg.get("przyjety_po_2_odrzuceniach", 0), "forced": wg.get("wykonany_mimo_odrzucen", 0),
                "no_verdict": wg.get("bez_rozstrzygniecia_D_None", 0),
                "no_verdict_after_rej": zodrz.get("bez_rozstrzygniecia_D_None", 0),
                "with_rejection": e5["rundy_z_odrzuceniem"]}
    f["enf"]["no_verdict_first"] = f["enf"]["no_verdict"] - f["enf"]["no_verdict_after_rej"]
    # „executed after two rejections”: każda runda wykonana mimo odrzuceń ma ich dokładnie 2
    assert all(x["enf_rejections"] == 2 for x in rounds if x.get("enf_outcome") == "wykonany_mimo_odrzucen")
    assert sum(f["enf"][k] for k in ("first", "after1", "after2", "forced", "no_verdict")) == f["on"]["measured"]
    return f


def fig_flow() -> None:
    """Rys. 4: przepływ kluczy, przebiegów i rund w obu ramionach E (styl CONSORT)."""
    f = flow_counts()
    fig, ax = plt.subplots(figsize=(3.5, 5.0))
    ax.set_xlim(0, 100)
    ax.set_ylim(-8, 100)
    ax.axis("off")
    fs = 6.5

    def box(x, y, txt, w=None, main=True):
        ax.text(x, y, txt, ha="center", va="center", fontsize=fs, color=TEXT, linespacing=1.25,
                bbox=dict(boxstyle="round,pad=0.35", facecolor="white" if main else "#f4f4f4",
                          edgecolor=SERIES if main else MUTED, linewidth=0.8))

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color=MUTED, linewidth=0.8, shrinkA=0, shrinkB=0))

    on, off, e = f["on"], f["off"], f["enf"]
    xl, xr, xc = 26, 74, 50
    box(xc, 96, f"{f['keys_all']} keys (model, dataset, draw 0–5)")
    arrow(xc, 93, xc, 85.5)
    ax.plot([xc, 69], [89.5, 89.5], color=MUTED, linewidth=0.8)
    box(84, 89.5, f"excluded {f['keys_plan_failed']}:\nNorth plan failed", main=False)
    box(xc, 82, f"{f['keys']} keys, order of arms\nrandomised within blocks")
    ax.plot([xl, xr], [77, 77], color=MUTED, linewidth=0.8)
    ax.plot([xc, xc], [78.8, 77], color=MUTED, linewidth=0.8)
    for x, d, name in ((xl, on, "ENF arm"), (xr, off, "control arm")):
        arrow(x, 77, x, 73.2)
        box(x, 70, f"{name}: {d['runs']} runs\n{d['rounds17']} rounds 1–7")
        arrow(x, 66.8, x, 50)
        box(x, 59, f"− {d['no_leader']} no leader yet\n− {d['no_exec']} duplicate only", main=False)
        box(x, 47.5, f"{d['measured']} measured\nrounds")
        arrow(x, 44.3, x, 31.3)
        box(x, 38, f"− {d['d_none']} not comparable\n(D = None)", main=False)
        box(x, 28, f"{d['analysed']} analysed\nrounds")
        ax.plot([x, x], [24.8, 20.5], color=MUTED, linewidth=0.8)
    ax.plot([xl, xr], [20.5, 20.5], color=MUTED, linewidth=0.8)
    arrow(xc, 20.5, xc, 19.2)
    box(xc, 13.5, f"E1: {f['e1_pairs']} pairs ({f['e1_excluded']} North pairs without an\n"
                  f"analysed round in an arm); availability: {f['keys']} pairs;\n"
                  f"outcome: {f['cv_pairs']} pairs (CV), {f['holdout_pairs']} (hold-out)")
    box(xc, -1.5,
        f"ENF arm, {on['measured']} measured rounds: {e['first']} accepted at once,\n"
        f"{e['after1']} after one rejection, {e['after2']} after two, {e['forced']} executed after\n"
        f"two rejections, {e['no_verdict']} without a verdict ({e['no_verdict_after_rej']} after a rejection,\n"
        f"{e['no_verdict_first']} on the first code); not the same 3 rounds as D = None",
        main=False)
    save(fig, "rys4_przeplyw")


def main() -> None:
    GEN.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    global LANG
    LANG = "en"
    write_numbers(numbers(), "numbers_en.tex")   # tekst główny po angielsku (main-par-test.tex)
    LANG = "pl"
    m = numbers()
    write_numbers(m)
    write_tab_p4()
    write_tab_budget_en()
    fig_p4()
    fig_e1()
    fig_flow()
    for k, v in m.items():
        print(f"{k:18s} {v}")


if __name__ == "__main__":
    main()
