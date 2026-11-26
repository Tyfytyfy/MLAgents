"""Zdarzenia LLM: jeden wiersz JSONL na wywołanie (rola, model, tokeny, czas, błąd).

Włączane zmienną MLAGENTS_LLM_EVENTS=plik.jsonl; bez niej nic się nie zmienia. Kontekst
zamówienia (zbiór, modele, powtórka) dopisuje MLAGENTS_LLM_CONTEXT (JSON).
"""

import json
import os
import time

from langchain_core.callbacks import BaseCallbackHandler


def _context() -> dict:
    try:
        return json.loads(os.getenv("MLAGENTS_LLM_CONTEXT", "") or "{}")
    except ValueError:
        return {}


class EventLogger(BaseCallbackHandler):
    def __init__(self, path: str, role: str | None, model: str, temperature: float, seed):
        self.path, self.base = path, {"role": role, "model": model, "temperature": temperature, "seed": seed,
                                      "reasoning": os.getenv("LOCAL_REASONING_EFFORT")}
        self.started = {}

    def _write(self, row: dict) -> None:
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps({**_context(), **self.base, **row}, ensure_ascii=False) + "\n")

    def on_chat_model_start(self, serialized, messages, *, run_id, **kw):
        self.started[run_id] = time.time()
        # długość promptu w znakach: input_tokens dużo mniejsze niż znaki/4 znaczy, że serwer obciął kontekst
        self.chars = sum(len(str(m.content)) for batch in messages for m in batch)

    def on_llm_end(self, response, *, run_id, **kw):
        gen = response.generations[0][0]
        msg = getattr(gen, "message", None)
        usage = getattr(msg, "usage_metadata", None) or {}
        meta = getattr(msg, "response_metadata", None) or {}
        self._write({"ok": True, "seconds": round(time.time() - self.started.pop(run_id, time.time()), 2),
                     "input_tokens": usage.get("input_tokens"), "output_tokens": usage.get("output_tokens"),
                     "finish_reason": meta.get("finish_reason"), "empty": not (gen.text or "").strip(),
                     "served_model": meta.get("model_name"), "prompt_chars": getattr(self, "chars", None)})

    def on_llm_error(self, error, *, run_id, **kw):
        self._write({"ok": False, "seconds": round(time.time() - self.started.pop(run_id, time.time()), 2),
                     "error": f"{type(error).__name__}: {str(error)[:200]}"})


def callbacks_for(role: str | None, model: str, temperature: float, seed) -> list:
    path = os.getenv("MLAGENTS_LLM_EVENTS", "").strip()
    return [EventLogger(path, role, model, temperature, seed)] if path else []
