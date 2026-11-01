"""Ocena raportowa na foldach nieużywanych do selekcji.

Zmierzony problem: wybieramy najlepszy pipeline po wyniku na foldach seed=42 i TEN SAM
wynik raportujemy. To wielokrotne użycie zbioru testowego — zawyżenie zmierzone na +0,004
(cmc: 0,5614 -> 0,5574; mfeat: 0,7440 -> 0,7397 na pięciu świeżych seedach). Wystarcza,
żeby odwrócić najbliższe porównania z baseline'ami, które liczone są raz, bez selekcji.

Reguła: dwa rozłączne zestawy foldów.
  selekcyjne  seed 42          — wszystko, co system robi w trakcie
  raportowe   5 innych seedów  — WYŁĄCZNIE końcowy pipeline i baseline'y

Liczba raportowana to średnia z pięciu seedów; rozrzut podawany obok.
"""

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

SELECTION_SEED = 42
REPORT_SEEDS = (7, 13, 21, 99, 123)
TIME_LIMIT = 900

_CV_LINE = re.compile(r"(_StratifiedKFold\(n_splits=\d+,\s*shuffle=True,\s*random_state=)(\d+)(\))")


def with_seed(code: str, seed: int) -> str:
    """Ten sam kod, inny seed foldów. Działa na kodzie z kanonicznym protokołem."""
    new, n = _CV_LINE.subn(rf"\g<1>{seed}\g<3>", code)
    if n == 0:
        raise ValueError("brak kanonicznej linii walidacji — kod nie przeszedł przez szablon")
    return new


def run_once(code: str, csv_path: str, time_limit: int = TIME_LIMIT) -> float | None:
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copy(csv_path, Path(tmp) / "data.csv")
        (Path(tmp) / "run.py").write_text(code, encoding="utf-8")
        try:
            r = subprocess.run([sys.executable, "run.py"], cwd=tmp, capture_output=True,
                               text=True, timeout=time_limit)
        except subprocess.TimeoutExpired:
            return None
        if r.returncode != 0:
            return None
        m = re.findall(r"^Accuracy:\s*([0-9.]+)", r.stdout, re.M)
        return float(m[-1]) if m else None


def report_eval(code: str, csv_path: str, seeds=REPORT_SEEDS, time_limit: int = TIME_LIMIT) -> dict:
    """Średnia i rozrzut na foldach raportowych. Nigdy nie używa seeda selekcyjnego.

    time_limit musi być co najmniej limitem wykonania w pętli: inaczej kod zaakceptowany
    w selekcji nie mieści się w ocenie (qwen, mfeat-fourier: strojony VotingClassifier
    ok. 20 min, limit 900 s, 0 z 5 seedów, raport pominięty).
    """
    assert SELECTION_SEED not in seeds
    scores = []
    for s in seeds:
        v = run_once(with_seed(code, s), csv_path, time_limit)
        if v is not None:
            scores.append(v)
    if not scores:
        return {"report_mean": None, "report_std": None, "report_n": 0}
    return {"report_mean": float(np.mean(scores)), "report_std": float(np.std(scores)),
            "report_n": len(scores), "report_scores": scores}
