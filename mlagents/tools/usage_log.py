"""Dziennik użycia narzędzi — pomiar, nie logowanie.

Rejestruje nie tylko „agent wywołał narzędzie", ale czy **następna decyzja zależała
od wyniku**. Bez tego nie odróżnimy agenta, który myśli, od agenta, który wywołuje
narzędzia dla ozdoby.

Uzasadnienie pomiarowe: gpt-4o miał w prompcie wszystkie pomiary i mimo to skopiował
hiperparametry z przykładu w 83% przypadków. Możliwość użycia informacji nie jest
tożsama z użyciem.

Wpis:
  agent, narzędzie, argumenty, skrót wyniku, czas
  decision_after      — co agent zrobił zaraz po wywołaniu (edycja, kolejne narzędzie, odpowiedź)
  result_referenced   — czy decyzja odwołuje się do wyniku (dopasowanie liczb/nazw z wyniku)
"""

import json
import re
import time
from pathlib import Path

LOG_NAME = "tool_usage.jsonl"


def _numbers_and_names(text: str) -> set[str]:
    """Tokeny, po których poznamy, że decyzja czerpie z wyniku narzędzia."""
    nums = set(re.findall(r"\d+\.\d{2,}", text or ""))
    names = set(re.findall(r"\b[A-Z][A-Za-z_]{3,}\b", text or ""))
    return nums | names


class UsageLog:
    def __init__(self, directory: str | Path | None, agent: str):
        self.path = Path(directory) / LOG_NAME if directory else None
        self.agent = agent
        self.entries: list[dict] = []
        self._pending: dict | None = None
        self._flushed: list[dict] = []
        # tokeny wszystkich wywołań LLM w pętli (nie tylko tych z narzędziami)
        self.tokens = {"input": 0, "output": 0, "cache_read": 0, "llm_calls": 0}

    def record_usage(self, response) -> None:
        """Sumuje usage_metadata odpowiedzi LLM (LangChain), jeśli jest."""
        u = getattr(response, "usage_metadata", None) or {}
        self.tokens["llm_calls"] += 1
        self.tokens["input"] += int(u.get("input_tokens", 0) or 0)
        self.tokens["output"] += int(u.get("output_tokens", 0) or 0)
        details = u.get("input_token_details") or {}
        self.tokens["cache_read"] += int(details.get("cache_read", 0) or 0)

    def record_call(self, tool: str, args: dict, result: str, seconds: float) -> None:
        entry = {"t": time.time(), "agent": self.agent, "tool": tool, "args": args,
                 "result_head": (result or "")[:300], "seconds": round(seconds, 3),
                 "decision_after": None, "result_referenced": None}
        self.entries.append(entry)
        self._pending = entry

    def record_decision(self, decision_text: str, kind: str) -> None:
        """Wołane, gdy agent zrobił coś po wywołaniu: edytował, odpowiedział, wywołał kolejne."""
        if not self._pending:
            return
        e = self._pending
        overlap = _numbers_and_names(e["result_head"]) & _numbers_and_names(decision_text)
        e["decision_after"] = kind
        e["result_referenced"] = bool(overlap)
        e["overlap"] = sorted(overlap)[:8]
        self._pending = None

    def flush(self) -> None:
        if not self.path or not self.entries:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            for e in self.entries:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        self._flushed.extend(self.entries)
        self.entries = []

    def summary(self) -> dict:
        # liczy wszystkie wpisy z tego przebiegu, także już zapisane na dysk
        entries = self._flushed + self.entries
        n = len(entries)
        ref = sum(1 for e in entries if e.get("result_referenced"))
        return {"calls": n, "result_referenced": ref,
                "referenced_share": (ref / n) if n else None,
                "tokens": dict(self.tokens)}
