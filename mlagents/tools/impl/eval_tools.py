"""Ocena: tania (quick_eval) do testowania hipotez i pełna (commit) do zatwierdzania.

quick_eval: 3 foldy na stratyfikowanej podpróbce ≤2000 wierszy, ~2 s. Dość, żeby
odróżnić „pomaga" od „szkodzi"; za mało, żeby raportować. Dlatego wynik quick_eval
nigdy nie trafia do historii — tylko do agenta.

commit: oznacza kod roboczy jako gotowy do pełnej walidacji. Sama walidacja odbywa się
zwykłą ścieżką (code_executor + record_result), żeby wynik przeszedł przez te same
kontrole, co wszystko inne.
"""

import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd

from mlagents.codegen.evaluation_template import enforce_evaluation_protocol
from mlagents.tools.registry import Tool, register

QUICK_ROWS = 2000
QUICK_SPLITS = 3
QUICK_TIMEOUT = 120


def _subsample(csv_path: str, target: str | None, n: int) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    col = target if (target and target in df.columns) else df.columns[-1]
    if len(df) <= n:
        return df
    return df.groupby(col, group_keys=False).apply(
        lambda g: g.sample(max(QUICK_SPLITS, int(n * len(g) / len(df))), random_state=0))


def quick_eval(state) -> str:
    code = state.get("working_code")
    if not code:
        return "brak kodu roboczego"
    target = (state.get("target_analysis") or {}).get("target_variable")
    try:
        code_q, _ = enforce_evaluation_protocol(code, n_splits=QUICK_SPLITS, seed=42)
    except Exception as exc:
        return f"nie udalo sie narzucic protokolu: {exc}"
    t0 = time.time()
    oof_quick = None
    with tempfile.TemporaryDirectory() as tmp:
        try:
            sample = _subsample(state["data_file_path"], target, QUICK_ROWS)
            sample.to_csv(Path(tmp) / "data.csv", index=False)
            orig_rows = list(sample.index)     # pozycja w probce -> wiersz oryginalnego zbioru
        except Exception as exc:
            return f"nie udalo sie przygotowac probki: {exc}"
        (Path(tmp) / "q.py").write_text(code_q, encoding="utf-8")
        try:
            r = subprocess.run([sys.executable, "q.py"], cwd=tmp, capture_output=True,
                               text=True, timeout=QUICK_TIMEOUT)
        except subprocess.TimeoutExpired:
            return f"PRZEKROCZONY CZAS ({QUICK_TIMEOUT}s) - kod jest za wolny nawet na probce"
        # zastepcze predykcje poza foldem (3 foldy, probka) - analiza bledow od iteracji 0,
        # zanim istnieje pelna ocena; build_workspace uzywa ich tylko, gdy nie ma pelnych
        oof_path = Path(tmp) / "oof_predictions.csv"
        if r.returncode == 0 and oof_path.exists():
            try:
                oof = pd.read_csv(oof_path)
                if oof["row"].max() < len(orig_rows):
                    oof["row"] = [orig_rows[int(i)] for i in oof["row"]]
                    oof_quick = oof
            except Exception:
                oof_quick = None
    if r.returncode != 0:
        tail = r.stderr.strip().split("\n")[-1][:200] if r.stderr else "(brak sladu)"
        return f"BLAD WYKONANIA: {tail}"
    acc = re.findall(r"^Accuracy:\s*([0-9.]+)", r.stdout, re.M)
    std = re.findall(r"^Fold std:\s*([0-9.]+)", r.stdout, re.M)
    pc = re.findall(r"^PER_CLASS_JSON:\s*(.+)$", r.stdout, re.M)
    out = [f"quick_eval ({QUICK_SPLITS} foldy, <= {QUICK_ROWS} wierszy, {time.time()-t0:.1f}s):"]
    if acc:
        out.append(f"  accuracy {float(acc[-1]):.4f}" + (f"  rozrzut foldow {float(std[-1]):.4f}" if std else ""))
        # migawka: framework przywroci najlepszy zmierzony stan, gdy agent nie zrobi commit
        state.setdefault("quick_snapshots", []).append({"score": float(acc[-1]), "code": code})
        if oof_quick is not None:
            try:
                from mlagents.agents.code_execution_agent import get_solutions_dir
                oof_quick.to_csv(Path(get_solutions_dir(state)) / "oof_quick.csv", index=False)
                state["data_workspace"] = None      # przestrzen robocza odswiezy sie z nowych predykcji
            except Exception:
                pass
    if pc:
        try:
            import json
            rec = json.loads(pc[-1]).get("recall", {})
            worst = sorted(rec.items(), key=lambda kv: kv[1])[:3]
            out.append("  najslabsze klasy: " + ", ".join(f"{k}: {v:.2f}" for k, v in worst))
        except Exception:
            pass
    prev = state.get("last_quick_eval")
    if acc and prev is not None:
        out.append(f"  zmiana wobec poprzedniego quick_eval: {float(acc[-1]) - prev:+.4f}")
    if acc:
        state["last_quick_eval"] = float(acc[-1])
    out.append("  UWAGA: to jest szybki test na probce, nie wynik raportowy.")
    return "\n".join(out)


def commit(state, note: str = "") -> str:
    if not state.get("working_code"):
        return "brak kodu roboczego do zatwierdzenia"
    state["commit_requested"] = True
    state["commit_note"] = note
    return "OK: kod roboczy oznaczony do pelnej walidacji (10 foldow). Zakoncz odpowiedz."


register(Tool("quick_eval", "Szybki test kodu roboczego: 3 foldy na podpróbce, ~2 s. Zwraca accuracy, "
              "rozrzut foldów i najsłabsze klasy. Do sprawdzania hipotez przed commit, NIE do raportowania.",
              {}, quick_eval, timeout=QUICK_TIMEOUT + 10))
register(Tool("commit", "Zatwierdza kod roboczy do pełnej 10-krotnej walidacji. Wywołaj, gdy quick_eval "
              "pokazał poprawę albo gdy chcesz zakończyć iterację.",
              {"note": {"type": "string", "description": "krótko: co zmieniono i dlaczego"}}, commit))
