"""Zadanie 0.5: zamrozone stany i powtorki zamowien."""

import json

from mlagents.control.state_snapshot import load_snapshot, maybe_snapshot, snapshot_path


def _exec(it, status="success"):
    return {"type": "code_execution", "execution_status": status, "iteration": it}


def _stan(**kw):
    return {"snapshot_states": True, "change_focus": "ensemble", "iteration_count": 3,
            "messages": [_exec(2)], **kw}


def test_zapis_tylko_przy_pierwszej_generacji_iteracji(tmp_path):
    p = maybe_snapshot(_stan(), str(tmp_path))
    assert p == snapshot_path(str(tmp_path), 3)
    assert load_snapshot(p)["change_focus"] == "ensemble"
    # po wykonaniu w tej iteracji (ponowna proba, kontrakt) stan nie jest juz "przed akcja"
    assert maybe_snapshot(_stan(messages=[_exec(3, "duplicate_retry")]), str(tmp_path)) is None
    assert maybe_snapshot(_stan(snapshot_states=False), str(tmp_path)) is None
    assert maybe_snapshot(_stan(iteration_count=0), str(tmp_path)) is None


def test_zamowienia_z_jednego_stanu_maja_rozne_ziarna():
    from mlagents.llm import generation_params
    st = {"generator_temperature": 0.7, "controller_seed": 0, "iteration_count": 5}
    ziarna = {generation_params({**st, "replay_index": j})[1] for j in range(30)}
    assert len(ziarna) == 30
    assert generation_params({**st, "replay_index": 3}) == generation_params({**st, "replay_index": 3})
    assert generation_params({**st, "generator_temperature": 0.0}) == (0.0, None)


def test_historia_kopiowana_bez_przyszlosci(tmp_path):
    from experiments.replay_state import _copy_history
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    for n in ("code_2_0.py", "code_3_0.py", "code_4_0.py", "metrics_iteration_3.json"):
        (src / n).write_text("x")
    (src / "trial_log.jsonl").write_text(
        json.dumps({"iteration": 2}) + "\n" + json.dumps({"iteration": 3}) + "\n")
    (src / "compliance_log.jsonl").write_text("{}\n")
    _copy_history(str(src), str(dst), 3)
    assert sorted(p.name for p in dst.iterdir()) == ["code_2_0.py", "trial_log.jsonl"]
    assert (dst / "trial_log.jsonl").read_text().count("\n") == 1


def test_wynik_zamowienia(tmp_path):
    from experiments.replay_state import outcome
    (tmp_path / "compliance_log.jsonl").write_text(
        json.dumps({"iteration": 3, "revision": 0, "duplicate": True, "compliant": False}) + "\n"
        + json.dumps({"iteration": 3, "revision": 1, "duplicate": False, "compliant": True,
                      "temperature": 0.7, "seed": 11}) + "\n")
    final = {"trial_log": [{"iteration": 2, "status": "success", "accuracy": 0.9},
                           {"iteration": 3, "revision": 1, "status": "success", "accuracy": 0.82}]}
    r = outcome(final, str(tmp_path), 3, leader_acc=0.81)
    assert r["executed"] and r["improved"] and r["compliant"] and not r["duplicate"]
    assert [g["temperature"] for g in r["generations"]] == [None, 0.7]
    r = outcome(final, str(tmp_path), 3, leader_acc=0.818)
    assert not r["improved"]   # ponizej delta 0,005


def test_dolna_granica_i_bonferroni():
    from experiments.replay_state import lower_bound, summarize
    assert lower_bound(0, 50, 0.05) == 0.0
    # Clopper-Pearson (dokladny, zachowawczy); tabela programu badan liczona Wilsonem daje 0,122
    assert 0.110 < lower_bound(30, 150, 0.05 / 30) < 0.118
    rows = [{"action": "a", "improved": i < 3, "compliant": True, "executed": True,
             "duplicate": False} for i in range(10)]
    s = summarize(rows)["a"]
    assert s["p_hat"] == 0.3 and s["eps_hat"] == 1.0


def test_graf_powtorki_konczy_sie_przed_walidacja():
    from mlagents.workflow import create_replay_workflow
    nodes = set(create_replay_workflow().get_graph().nodes)
    assert {"code_generator_agent", "code_executor_agent", "debugger_agent"} <= nodes
    assert "validation_agent" not in nodes and "improvement_agent" not in nodes


def test_sukces_jak_w_dowodzie_tw2_przy_stanie_tuz_pod_celem():
    from experiments.replay_state import improved
    # mfeat s12 stan 5 z pilotazu: lider 0,8419, cel 0,8425
    assert improved(0.843, 0.8419, target=0.8425)          # dojscie do celu wystarcza
    assert not improved(0.843, 0.8419)                     # definicja pilotazu zada > 0,8469
    assert not improved(0.8424, 0.8419, target=0.8425)
    # daleko od celu obie definicje to lider + delta
    assert improved(0.80, 0.79, target=0.90) and improved(0.80, 0.79)
    assert not improved(0.794, 0.79, target=0.90)
    assert improved(0.795, 0.79, target=0.90)              # >= jak w kroku 2
    assert not improved(None, 0.79, target=0.90)


def test_shard_zaweza_tylko_etap_2():
    from experiments.replay_state import in_shard
    assert in_shard(1, 5, (92, 100)) and in_shard(2, 5, None)
    assert in_shard(2, 92, (92, 100)) and in_shard(2, 99, (92, 100))
    assert not in_shard(2, 100, (92, 100)) and not in_shard(2, 91, (92, 100))
    # rozlaczne przedzialy pokrywaja reszte dokladnie raz
    shards = [(92, 96), (96, 100), (100, 104), (104, 108), (108, 112), (112, 116), (116, 120)]
    assert all(sum(in_shard(2, j, sh) for sh in shards) == 1 for j in range(92, 120))
