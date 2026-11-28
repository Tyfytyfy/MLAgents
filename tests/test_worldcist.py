"""WorldCIST: plan -> cały graf -> holdout -> analiza na atrapie modelu; awarie, wznawianie, izolacja kosztów."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).parent))
import fake_llm_scenarios as fake  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PY = [sys.executable, "-W", "ignore", "-m"]


@pytest.fixture(scope="module")
def suite(tmp_path_factory):
    base = tmp_path_factory.mktemp("wc")
    (base / "holdout").mkdir()
    for k, name in enumerate(("toy__s0", "toy__s1", "duo__s0")):
        rng = np.random.default_rng(k)
        X = pd.DataFrame(rng.normal(size=(150, 4)), columns=list("abcd"))
        X["class"] = np.where(X["a"] + X["b"] > 0, "c0", "c1")
        d = base / "suite" / name
        d.mkdir(parents=True)
        X.iloc[:120].to_csv(d / f"{name}.csv", index=False)
        X.iloc[120:].to_csv(base / "holdout" / f"{name}.csv", index=False)
        (d / "config.yaml").write_text(yaml.safe_dump({"dataset_name": name, "dataset_path": f"{name}.csv",
                                                       "target_column": "class", "objective": "classify, accuracy",
                                                       "dataset_description": "toy"}))
    return base


@pytest.fixture(scope="module")
def server():
    srv, url = fake.start()
    yield url
    srv.shutdown()


def env(url):
    # jak na serwerze: śledzenie i nadpisania ról w środowisku nie mogą niczego zmienić
    return dict(os.environ, OLLAMA_BASE_URL=url, OPENAI_API_KEY="NIE-UZYWAC", LLM_MODEL_DATA_AGENT="openai:gpt-4o",
                LLM_PROVIDER="anthropic", LANGCHAIN_TRACING_V2="true", WORLDCIST_INFRA_WAIT="0")


def call(url, module, *args):
    return subprocess.run(PY + [f"experiments.worldcist.{module}", *map(str, args)], cwd=ROOT, env=env(url),
                          capture_output=True, text=True, timeout=500)


def replay(url, suite, out, stage, model, *extra):
    return call(url, "cross_replay", stage, "--model", model, "--suite", suite / "suite", "--out", out, *extra)


def rows(path):
    from experiments.worldcist.cross_replay import read_rows
    return read_rows(Path(path))


def test_pelny_przebieg(suite, server, tmp_path):
    out = tmp_path
    fake.REQUESTS.clear()
    for m in ("none", "default", "fake-good", "fake-ignore", "fake-badjson", "fake-noalgo"):
        r = replay(server, suite, out, "plan", m)
        assert r.returncode == 0, r.stderr[-800:]
    plans = {tuple(p["key"]): p for p in rows(out / "plans.jsonl")}
    assert len(plans) == 6 * 3
    assert all(not p["ok"] and p["role"] == "data" for k, p in plans.items() if k[0] == "fake_badjson")
    assert all(not p["ok"] and p["role"] == "target" for k, p in plans.items() if k[0] == "fake_noalgo")
    # analiza: jeden model we wszystkich rolach, T = 0,7, różne ziarna, śledzenie wyłączone mimo .env
    assert {b["model"] for b in fake.REQUESTS} == {"fake-good", "fake-ignore", "fake-badjson", "fake-noalgo"}
    assert {b["temperature"] for b in fake.REQUESTS} == {0.7} and all(b.get("max_tokens") == 16384 for b in fake.REQUESTS)
    # braki danych liczone z pliku, nie z opisu modelu
    import gzip
    import pickle
    for p in plans.values():
        if p["ok"]:
            st = pickle.load(gzip.open(out / p["path"]))
            assert st["data_analysis"]["missing"] == "no missing"
            assert ("omit_plan" in st["feature_engineering"]) == (p["key"][0] == "none")
    for coder in ("fake-good", "fake-bug"):
        r = replay(server, suite, out, "code", coder, "--iterations", "3", "--planners", "fake-good", "fake-ignore", "fake-badjson")
        assert r.returncode == 0, r.stderr[-1500:]
        r = replay(server, suite, out, "code", coder, "--iterations", "1", "--planners", "none", "default")
        assert r.returncode == 0, r.stderr[-1500:]
    loops = {tuple(x["key"]): x for x in rows(out / "loops.jsonl")}
    assert len(loops) == 3 * 2 * 3
    ok = loops[("fake_good", "fake_good", "toy__s0", 0, 0)]
    assert ok["s0"] and ok["iterations_done"] == 3 and ok["final_code"] and ok["cv_accuracy"] > 0.8
    bug = loops[("fake_good", "fake_bug", "toy__s0", 0, 0)]
    assert not bug["s0"] and bug["s1"]                  # naprawa debuggera nie jest odrzucana jako duplikat
    assert all(x.get("plan_failed") and x["role"] == "data" for k, x in loops.items() if k[0] == "fake_badjson")
    # pierwsza odpowiedź generatora (nie debuggera) i tekst planu w prompcie
    assert "PLAN-TEXT-fake-good" in json.dumps([b for b in fake.REQUESTS if b["model"] == "fake-bug"])
    gen_none = [b["messages"][0]["content"] for b in fake.REQUESTS
                if "create an ML pipeline" in b["messages"][0]["content"] and "Implement the Plan" not in b["messages"][0]["content"]]
    assert gen_none and all("Scaling Method" not in p for p in gen_none)
    # holdout nie trafia do żadnego zapytania
    hold = pd.read_csv(suite / "holdout" / "toy__s0.csv")
    needles = [f"{v:.12f}"[:12] for v in hold["a"].values[:5]]
    assert not any(n in json.dumps(b) for b in fake.REQUESTS for n in needles)
    # wznowienie nic nie dokłada; ucięty ostatni wiersz nie psuje odczytu
    n = len(rows(out / "loops.jsonl"))
    with open(out / "loops.jsonl", "a") as f:
        f.write('{"key": ["x", "y"')
    r = replay(server, suite, out, "code", "fake-good", "--iterations", "3", "--planners", "fake-good", "fake-ignore", "fake-badjson")
    assert r.returncode == 0 and len(rows(out / "loops.jsonl")) == n
    for extra in (["--source", "loops"], ["--source", "orders"], ["--source", "loops", "--iteration0"]):
        r = call(server, "holdout_eval", "--suite", suite / "suite", "--holdout", suite / "holdout", "--out", out, *extra)
        assert r.returncode == 0, r.stderr[-800:]
    assert len(rows(out / "holdout_loops_it0.jsonl")) > 0
    assert all(e.get("prompt_chars") for e in map(json.loads, open(out / "events.jsonl")) if e["ok"])
    assert rows(out / "models.jsonl")
    h = {tuple(x["key"]): x for x in rows(out / "holdout_loops.jsonl")}
    assert h[("fake_good", "fake_good", "toy__s0", 0, 0)]["category"] == "ok"
    r = call(server, "baseline", "--suite", suite / "suite", "--holdout", suite / "holdout", "--out", out / "baseline.json")
    assert r.returncode == 0, r.stderr[-800:]
    r = call(server, "analyze", "--suite", suite / "suite", "--out", out, "--baseline", out / "baseline.json", "--json", out / "a.json")
    assert r.returncode == 0, r.stderr[-1500:]
    res = json.load(open(out / "a.json"))
    assert set(res["complete_datasets"]) == {"toy__s0", "toy__s1", "duo__s0"}
    assert res["plan_failures"] == {"fake_badjson|data": 3, "fake_noalgo|target": 3}
    # nieudany plan liczy się jako porażka (1 z 3 planistów), w wariancie pomocniczym jest pomijany
    assert res["factors"]["s0"]["coder"]["means"] == {"fake_bug": 0.0, "fake_good": 0.6667}
    assert res["factors_excluding_plan_failures"]["s0"]["coder"]["means"] == {"fake_bug": 0.0, "fake_good": 1.0}
    assert "fake_good|code_generator_agent" in res["events"] and res["events"]["fake_good|ALL"]["truncated"] == 0
    assert set(res["primary"]["p"]) == {"H1 wykonawca -> S0", "H2 kod realizuje dostany plan"}
    h3 = res["h3_planner_quality"]["test"]
    assert {"null_mean", "null_p95"} <= set(h3) and set(res["decomposition"]["s0"]) >= {"planner", "coder", "residual"}
    assert res["eval_missing"] == 0 and "it0_vs_controls" in res
    r = call(server, "report", "--analysis", out / "a.json", "--paper", out / "paper", "--md", out / "w.md")
    assert r.returncode == 0 and "\\newcommand{\\PHolmHOne}" in (out / "paper" / "generated" / "numbers.tex").read_text()
    r = call(server, "gate", "--suite", suite / "suite", "--out", out, "--need", "1")
    assert r.returncode == 1 and "NIE PRZESZŁA" in r.stdout          # atrapy planują to samo: bramka ma to złapać


def test_tryb_myslenia_per_konfiguracja(suite, server, tmp_path):
    fake.REQUESTS.clear()
    for m in ("fake-good+think", "fake-ignore"):
        r = replay(server, suite, tmp_path, "plan", m, "--datasets", "toy__s0")
        assert r.returncode == 0, r.stderr[-800:]
    eff = {(b["model"], b.get("reasoning_effort")) for b in fake.REQUESTS}
    assert eff == {("fake-good", "medium"), ("fake-ignore", "none")}
    keys = {tuple(p["key"])[0] for p in rows(tmp_path / "plans.jsonl")}
    assert keys == {"fake-good_think", "fake-ignore"} or keys == {"fake_good_think", "fake_ignore"}
    ev = [json.loads(l) for l in open(tmp_path / "events.jsonl")]
    assert {e["reasoning"] for e in ev} == {"medium", "none"}


def test_awarie(suite, server, tmp_path):
    r = replay(server, suite, tmp_path, "plan", "fake-down")
    assert r.returncode != 0 and "ZATRZYMANE" in r.stderr
    assert rows(tmp_path / "plans.jsonl") == []                   # wiersz infra nie jest wynikiem
    r = replay(server, suite, tmp_path / "x", "plan", "model-ktorego-nie-ma")
    assert r.returncode != 0 and "nie ma modelu" in r.stderr
    (tmp_path / "bad" / "x__s0").mkdir(parents=True)
    (tmp_path / "bad" / "x__s0" / "config.yaml").write_text(yaml.safe_dump(
        {"dataset_name": "x__s0", "dataset_path": "nie_ma.csv", "target_column": "class", "objective": "o"}))
    r = call(server, "cross_replay", "plan", "--model", "fake-good", "--suite", tmp_path / "bad", "--out", tmp_path / "o")
    assert r.returncode != 0 and rows(tmp_path / "o" / "plans.jsonl") == []    # błąd obudowy: stop, brak wyniku


def test_zgodnosc_z_planem():
    from experiments.worldcist.adherence import adherence, dropped, plan_algorithm, plan_scaler
    code = "from sklearn.preprocessing import RobustScaler\n# plan suggested RobustScaler, BUT\ns = 'RobustScaler()'\nm = StandardScaler()"
    assert adherence({"scaling_method": "RobustScaler"}, code, [])["scaler_ok"] is False
    assert adherence({"scaling_method": "Standardization"}, code, [])["scaler_ok"] is True
    assert adherence({"scaling_method": "none (trees)"}, code, [])["scaler_ok"] is False
    assert plan_scaler("StandardScaler (RobustScaler if outliers)") is None and plan_scaler("") is None
    assert plan_algorithm("Random Forest") == "RandomForestClassifier" and plan_algorithm("LDA") == "LinearDiscriminantAnalysis"
    assert dropped("cols = ['a', 'b']\nX = X.drop(columns=cols)\nnum = ['c']") == {"a", "b"}
    ok = adherence({"features_to_drop": ["a", "class", "zz"]}, "X = X.drop(columns=['a'])", ["a", "class"], target="class")
    assert ok["drop_ok"] is True
    assert adherence({"features_to_drop": "a"}, "x = 1", ["a"])["drop_ok"] is None
    assert adherence({"scaling_method": "RobustScaler"}, "", [])["scaler_ok"] is None


def test_werdykt_i_atrapy_holdoutu():
    from experiments.worldcist.holdout_eval import verdict
    assert verdict(1.0, 1.0) is False and verdict(1.0, 0.99) is True
    assert verdict(0.985, 0.96) is None and verdict(0.985, 0.6) is True


def test_podzialy_rozlaczne_bez_wspolnych_duplikatow():
    from experiments.worldcist.prepare_data import split
    df = pd.DataFrame({"x": list(range(50)) * 2, "t": [f"c{i % 2}" for i in range(50)] * 2})
    (tr0, ho0), (tr1, ho1) = split(df, "t", 0), split(df, "t", 1)
    assert not set(df.iloc[tr0]["x"]) & set(df.iloc[ho0]["x"]) and len(tr0) + len(ho0) == 100
    assert not set(ho0) & set(ho1)


def test_odczyt_wierszy(tmp_path):
    from experiments.worldcist.cross_replay import read_rows
    p = tmp_path / "x.jsonl"
    p.write_text('{"key": [1], "a": 1}\n{"key": [2], "infra": true}\n{"key": [3], "a": 3}\n{"key": [3], "void": true}\n'
                 '{"key": [4], "category": "timeout"}\n{"key": [4], "category": "ok"}\n{"key": [5]')
    got = {tuple(r["key"]): r for r in read_rows(p)}
    assert set(got) == {(1,), (4,)} and got[(4,)]["category"] == "ok"


def test_reguly_algorytmow_i_planu():
    from experiments.worldcist.adherence import plan_algorithm
    from experiments.worldcist.cross_replay import check_plan, failing_role
    assert plan_algorithm("Gradient Boosting (HistGradientBoostingClassifier)") == "HistGradientBoostingClassifier"
    assert plan_algorithm("K-Nearest Neighbors") == "KNeighborsClassifier" and plan_algorithm("Linear SVM") == "LinearSVC"
    assert plan_algorithm("Support Vector Machine") == "SVC" and plan_algorithm("nic") is None
    assert check_plan({"feature_engineering": {"plan": "x"}, "target_analysis": {"recommended_algorithms": []}}) == "target"

    def boom():
        raise KeyError("x")
    import types
    for name, want in (("improvement", "framework"), ("validation", "framework"), ("data", "data")):
        fake_file = f"/x/mlagents/agents/{name}_agent.py"
        code = compile("def f(g):\n    g()\n", fake_file, "exec")
        ns = {}
        exec(code, ns)
        try:
            ns["f"](boom)
        except KeyError as e:
            assert failing_role(e) == want, (name, failing_role(e))


def test_merge_rerun_replaces_keys(tmp_path):
    from experiments.worldcist.merge_rerun import merge
    main, rerun, out = tmp_path / "m", tmp_path / "r", tmp_path / "o"
    main.mkdir(); rerun.mkdir()
    k_old, k_keep = ["a", "north", "d__s0", 0, 0], ["a", "qwen", "d__s0", 0, 0]
    w = lambda p, rows: p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    w(main / "loops.jsonl", [{"key": k_old, "s0": False}, {"key": k_keep, "s0": True}])
    w(rerun / "loops.jsonl", [{"key": k_old, "s0": True}])
    w(main / "events.jsonl", [{"key": k_old, "stage": "code", "v": "old"}, {"key": k_keep, "stage": "code"}])
    w(rerun / "events.jsonl", [{"key": k_old, "stage": "code", "v": "new"}])
    w(main / "plans.jsonl", [{"key": ["a", "d__s0", 0], "ok": True}])
    assert merge(main, rerun, out) == {"replaced": 1, "kept": 1, "events": 2}
    rows = {tuple(json.loads(l)["key"]): json.loads(l) for l in (out / "loops.jsonl").read_text().splitlines()}
    assert rows[tuple(k_old)]["s0"] is True and rows[tuple(k_keep)]["s0"] is True
    assert [json.loads(l).get("v") for l in (out / "events.jsonl").read_text().splitlines()] == [None, "new"]
