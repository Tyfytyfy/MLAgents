"""Pętla narzędziowa: model proponuje wywołanie, wykonawca je uruchamia, wynik wraca.

Jedna implementacja dla wszystkich agentów. Budżet wywołań jest twardy — agent
z narzędziami może kręcić się w kółko, a to musi mieć koniec.

Przepływ:
    messages -> model -> tool_calls?
        tak: wykonaj kazde, dopisz wyniki jako wiadomosci narzedzi, powtorz
        nie: zwroc tresc odpowiedzi
"""

import json
import time

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from mlagents.tools.registry import select
from mlagents.tools.usage_log import UsageLog


def run_tool(tool, state, args: dict) -> str:
    try:
        return str(tool.fn(state, **(args or {})))
    except TypeError as exc:
        return f"BLAD ARGUMENTOW: {exc}"
    except Exception as exc:
        return f"BLAD NARZEDZIA {tool.name}: {type(exc).__name__}: {exc}"


def run_with_tools(llm, prompt: str, tool_names: list[str], state, *, agent: str,
                   max_calls: int = 12, system: str | None = None,
                   log_dir=None) -> tuple[str, UsageLog]:
    """Zwraca (ostateczna_odpowiedz, dziennik_uzycia)."""
    tools = select(tool_names)
    by_name = {t.name: t for t in tools}
    bound = llm.bind_tools([t.schema() for t in tools]) if tools else llm
    if "Anthropic" in type(llm).__name__:
        # bufor promptu: API samo przesuwa punkt na koniec rosnacej rozmowy,
        # wiec kazde kolejne wywolanie w petli czyta poprzedni prefiks z bufora
        bound = bound.bind(cache_control={"type": "ephemeral"})
    log = UsageLog(log_dir, agent)

    messages = []
    if system:
        messages.append(SystemMessage(content=system))
    messages.append(HumanMessage(content=prompt))

    calls = 0
    while True:
        response = bound.invoke(messages)
        log.record_usage(response)
        tool_calls = getattr(response, "tool_calls", None) or []
        if not tool_calls or calls >= max_calls:
            text = response.content if isinstance(response.content, str) else str(response.content)
            log.record_decision(text, "final_answer")
            if tool_calls and calls >= max_calls:
                text += f"\n\n[budzet {max_calls} wywolan narzedzi wyczerpany]"
            log.flush()
            return text, log

        messages.append(response)
        # tekst rozumowania towarzyszący wywołaniom - to w nim agent odwołuje się do wyników
        reasoning = response.content if isinstance(response.content, str) else str(response.content or "")
        for tc in tool_calls:
            name = tc.get("name") if isinstance(tc, dict) else tc.name
            args = tc.get("args", {}) if isinstance(tc, dict) else tc.args
            call_id = tc.get("id") if isinstance(tc, dict) else tc.id
            tool = by_name.get(name)
            t0 = time.time()
            if tool is None:
                result = f"BLAD: narzedzie '{name}' nie jest dostepne dla tego agenta"
            else:
                log.record_decision(reasoning + "\n" + json.dumps(args, ensure_ascii=False), "tool_call")
                result = run_tool(tool, state, args)
            log.record_call(name, args, result, time.time() - t0)
            messages.append(ToolMessage(content=result, tool_call_id=call_id or name))
            calls += 1
            print(f"    [{agent}] {name}({json.dumps(args, ensure_ascii=False)[:80]}) "
                  f"-> {result[:90].replace(chr(10), ' ')}")
