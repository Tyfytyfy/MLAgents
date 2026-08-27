"""Budowa wektora kontekstu podawanego kontrolerom kontekstowym."""

import numpy as np

from mlagents.control.base import RUN_STATE_FEATURE_NAMES
from mlagents.meta.features import META_FEATURE_NAMES, meta_vector

CONTEXT_FEATURE_NAMES = ["bias"] + META_FEATURE_NAMES + RUN_STATE_FEATURE_NAMES
CONTEXT_DIM = len(CONTEXT_FEATURE_NAMES)


def run_state_vector(run_state: dict) -> np.ndarray:
    return np.array([float(run_state.get(k, 0.0)) for k in RUN_STATE_FEATURE_NAMES], dtype=float)


def build_context(meta: dict | None, run_state: dict | None) -> np.ndarray:
    """[wyraz wolny | metacechy zbioru | stan przebiegu] -> wektor o stałej długości."""
    m = meta_vector(meta or {})
    r = run_state_vector(run_state or {})
    x = np.concatenate([[1.0], m, r])
    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
