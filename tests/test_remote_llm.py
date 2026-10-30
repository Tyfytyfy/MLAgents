"""Brama do zdalnego modelu i sprawdzenie serwera - bez Dockera, na atrapie z kluczem API."""

import asyncio
import importlib.util
import json
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _wolny_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _czekaj(port: int, sciezka="/health", limit=10.0):
    t0 = time.time()
    while time.time() - t0 < limit:
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}{sciezka}", timeout=1)
            return
        except (urllib.error.URLError, ConnectionError, OSError):
            time.sleep(0.1)
    raise TimeoutError(port)


@pytest.fixture
def atrapa(tmp_path):
    port = _wolny_port()
    log = tmp_path / "fake.jsonl"
    p = subprocess.Popen([sys.executable, str(ROOT / "tests" / "fake_openai_server.py"), str(port)],
                         env={"FAKE_API_KEY": "k1", "FAKE_LOG": str(log), "PATH": ""})
    _czekaj(port)
    yield port, log
    p.terminate()
    p.wait()


@pytest.fixture
def brama(atrapa):
    spec = importlib.util.spec_from_file_location("tcp_forward", ROOT / "deploy" / "tcp_forward.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    port = _wolny_port()
    petla = asyncio.new_event_loop()
    zadanie = petla.create_task(mod.serve(port, "127.0.0.1", atrapa[0]))
    watek = threading.Thread(target=petla.run_forever, daemon=True)
    watek.start()
    _czekaj(port)
    yield port, atrapa[1]
    async def _zatrzymaj():
        zadanie.cancel()
        await asyncio.gather(zadanie, return_exceptions=True)
    asyncio.run_coroutine_threadsafe(_zatrzymaj(), petla).result(timeout=5)
    petla.call_soon_threadsafe(petla.stop)
    watek.join(timeout=5)


def test_brama_przepuszcza_health_bez_klucza(brama):
    port, _ = brama
    assert urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2).status == 200


def test_brama_i_klucz_api(brama):
    port, log = brama
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=b'{"model": "m"}', method="POST",
                                 headers={"Content-Type": "application/json"})
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(req, timeout=2)
    assert e.value.code == 401
    req.add_header("Authorization", "Bearer k1")
    assert json.loads(urllib.request.urlopen(req, timeout=2).read())["model"] == "m"


def test_petla_przez_brame_wysyla_klucz_i_szablon(brama, monkeypatch):
    port, log = brama
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("LLM_MODEL", "fake-qwen")
    monkeypatch.setenv("OLLAMA_BASE_URL", f"http://127.0.0.1:{port}/v1")
    monkeypatch.setenv("OLLAMA_API_KEY", "k1")
    monkeypatch.setenv("LOCAL_CHAT_TEMPLATE_KWARGS", '{"enable_thinking": false}')
    monkeypatch.setenv("MLAGENTS_LOCAL_ONLY", "1")
    from mlagents import llm
    assert llm.get_llm("code_generator_agent", temperature=0.0).invoke("x").content == "x = 42"
    body = json.loads(log.read_text().splitlines()[-1])["body"]
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["temperature"] == 0.0 and body["model"] == "fake-qwen"


def test_llm_check_rozgrzanie_i_powtarzalnosc(brama, monkeypatch, capsys):
    port, log = brama
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("LLM_MODEL", "fake-qwen")
    monkeypatch.setenv("OLLAMA_BASE_URL", f"http://127.0.0.1:{port}/v1")
    monkeypatch.setenv("OLLAMA_API_KEY", "k1")
    for k in [k for k in __import__("os").environ if k.startswith("LLM_MODEL_")]:
        monkeypatch.delenv(k)
    spec = importlib.util.spec_from_file_location("llm_check", ROOT / "deploy" / "llm_check.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main(["--n", "3", "--temperatures", "0", "--warmup", "2", "--code-prompt",
                     "--require-deterministic"]) == 0
    out = capsys.readouterr().out
    assert "rozgrzanie 2/2" in out and "roznych odpowiedzi 1" in out
    assert len(log.read_text().splitlines()) == 5                # 2 rozgrzania + 3 pomiary
