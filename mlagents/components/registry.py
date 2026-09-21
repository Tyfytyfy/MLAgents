"""Registry of user- or LLM-defined pipeline components.

Motivation, measured: the loop searches the same model family it started with (SVC on cmc,
HistGB on steel); iterations add no exploitable diversity (analysis/history_ensemble.py,
gain 0 +- noise). The only lever left is the *space* itself. A component is a
sklearn-compatible class the LLM (or a person) writes once; after validation it becomes a
new value of one field of the surrogate search space and the deterministic controller
decides whether to use it. The LLM extends the candidate set; it never selects. Guarantees
of the controller therefore hold conditionally on the candidate set.

A component is a single .py file in `store/` whose first line is a JSON header:

    # component: {"name": "...", "field": "scaler|selector|sampler|model|decision",
    #             "class_name": "...", "description": "..."}

Path form used inside the search space: "component:<name>".

Validation before registration (define()):
  static   - parses; imports only from ALLOWED_MODULES; no I/O, exec, eval, subprocess
  api      - class exists, subclasses BaseEstimator, has the methods the field needs
  behavior - instantiated with defaults (decision: with a LogisticRegression inside),
             fit + transform/predict on a 200-row sample, output shape sane, clone() works
"""

import ast
import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd

STORE = Path(__file__).parent / "store"
PREFIX = "component:"
FIELDS = ("scaler", "selector", "sampler", "model", "decision")

ALLOWED_MODULES = ("numpy", "pandas", "sklearn", "imblearn", "scipy", "math", "typing",
                   "collections", "itertools", "functools", "warnings", "dataclasses")
FORBIDDEN_NAMES = {"open", "exec", "eval", "compile", "__import__", "input", "globals",
                   "locals", "breakpoint", "os", "sys", "subprocess", "socket", "pickle",
                   "shutil", "pathlib", "requests", "urllib"}
REQUIRED_METHODS = {
    "scaler": ("fit", "transform"),
    "selector": ("fit", "transform"),
    "sampler": ("fit_resample",),
    "model": ("fit", "predict"),
    "decision": ("fit", "predict"),
}
SAMPLE_ROWS = 200


@dataclass
class Component:
    name: str
    field: str
    class_name: str
    description: str
    code: str

    @property
    def path(self) -> str:
        return PREFIX + self.name

    def load_class(self):
        ns = {"__name__": f"component_{self.name}"}
        exec(compile(self.code, f"<component {self.name}>", "exec"), ns)  # noqa: S102 - validated code
        return ns[self.class_name]


# ---------------------------------------------------------------- static checks

def _static_problems(code: str, class_name: str) -> list[str]:
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"syntax error: {exc.msg} (line {exc.lineno})"]
    problems = []
    classes = [n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
    if class_name not in classes:
        problems.append(f"class '{class_name}' not defined (found: {classes or 'none'})")
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            for mod in names:
                if not mod.split(".")[0] in ALLOWED_MODULES:
                    problems.append(f"import of '{mod}' not allowed")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            problems.append(f"use of '{node.id}' not allowed")
        elif isinstance(node, ast.Attribute) and node.attr in ("system", "popen", "__subclasses__"):
            problems.append(f"attribute '{node.attr}' not allowed")
    return sorted(set(problems))


# ---------------------------------------------------------------- behavioral checks

def _sample(csv_path: str | Path | None, target: str | None):
    """Small numeric (X, y) — from the real dataset when given, synthetic otherwise."""
    if csv_path and target:
        df = pd.read_csv(csv_path)
        df = df.dropna(subset=[target])
        if len(df) > SAMPLE_ROWS:
            parts = [g.sample(max(3, int(SAMPLE_ROWS * len(g) / len(df))), random_state=0)
                     for _, g in df.groupby(target)]
            df = pd.concat(parts)
        X = df.drop(columns=[target])
        for col in X.select_dtypes(include=["object", "category", "bool"]).columns:
            X[col] = pd.factorize(X[col].astype(str))[0]
        X = X.apply(pd.to_numeric, errors="coerce").fillna(0)
        y = pd.Series(pd.factorize(df[target].astype(str), sort=True)[0], index=X.index)
        return X.reset_index(drop=True), y.reset_index(drop=True)
    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.normal(size=(SAMPLE_ROWS, 6)), columns=[f"f{i}" for i in range(6)])
    X["cat"] = rng.randint(0, 4, SAMPLE_ROWS)
    y = pd.Series((X["f0"] + X["f1"] > 0).astype(int) + (X["f2"] > 1).astype(int))
    return X, y


def _behavior_problems(comp: Component, X, y) -> list[str]:
    from sklearn.base import BaseEstimator, clone
    from sklearn.linear_model import LogisticRegression

    try:
        cls = comp.load_class()
    except Exception as exc:
        return [f"code does not execute: {type(exc).__name__}: {exc}"]
    if not (isinstance(cls, type) and issubclass(cls, BaseEstimator)):
        return [f"{comp.class_name} must subclass sklearn.base.BaseEstimator"]
    missing = [m for m in REQUIRED_METHODS[comp.field] if not callable(getattr(cls, m, None))]
    if missing:
        return [f"{comp.class_name} lacks method(s): {missing}"]
    if comp.field != "sampler" and callable(getattr(cls, "fit_resample", None)):
        return ["only a sampler may define fit_resample"]
    if comp.field == "sampler" and callable(getattr(cls, "transform", None)):
        return ["a sampler must not define transform (imblearn pipeline rule)"]

    try:
        inst = cls(estimator=LogisticRegression(max_iter=200)) if comp.field == "decision" else cls()
    except Exception as exc:
        return [f"cannot instantiate with defaults: {type(exc).__name__}: {exc}"]
    try:
        clone(inst)
    except Exception as exc:
        return [f"clone() fails - every __init__ argument must be stored as an attribute of the same name: {exc}"]

    problems = []
    try:
        n = len(X)
        if comp.field in ("scaler", "selector"):
            out = inst.fit(X, y).transform(X)
            out = np.asarray(out)
            if out.ndim != 2 or out.shape[0] != n or out.shape[1] == 0:
                problems.append(f"transform returned shape {out.shape}, expected ({n}, >0)")
            elif not np.isfinite(out.astype(float)).all():
                problems.append("transform produced NaN/inf")
        elif comp.field == "sampler":
            Xr, yr = inst.fit_resample(X, y)
            if len(Xr) != len(yr) or len(Xr) == 0:
                problems.append(f"fit_resample returned {len(Xr)} rows / {len(yr)} labels")
            elif len(set(np.asarray(yr).tolist())) < 2:
                problems.append("fit_resample dropped all but one class")
        else:
            pred = np.asarray(inst.fit(X, y).predict(X))
            if pred.shape != (n,):
                problems.append(f"predict returned shape {pred.shape}, expected ({n},)")
            elif not set(pred.tolist()) <= set(np.unique(y).tolist()):
                problems.append("predict returned labels outside the training classes")
            if callable(getattr(inst, "predict_proba", None)):
                proba = np.asarray(inst.predict_proba(X))
                if proba.shape != (n, len(np.unique(y))):
                    problems.append(f"predict_proba shape {proba.shape}, expected ({n}, {len(np.unique(y))})")
    except Exception as exc:
        problems.append(f"fails on a {len(X)}-row sample: {type(exc).__name__}: {str(exc)[:160]}")
    return problems


# ---------------------------------------------------------------- store

def _header(comp: Component) -> str:
    meta = {k: v for k, v in asdict(comp).items() if k != "code"}
    return "# component: " + json.dumps(meta, ensure_ascii=False)


def _parse(path: Path) -> Component | None:
    text = path.read_text(encoding="utf-8")
    first, _, rest = text.partition("\n")
    m = re.match(r"#\s*component:\s*(\{.*\})\s*$", first)
    if not m:
        return None
    meta = json.loads(m.group(1))
    return Component(code=rest, **meta)


def all_components() -> list[Component]:
    if not STORE.exists():
        return []
    out = []
    for p in sorted(STORE.glob("*.py")):
        c = _parse(p)
        if c:
            out.append(c)
    return out


def get(name_or_path: str) -> Component | None:
    name = name_or_path[len(PREFIX):] if name_or_path.startswith(PREFIX) else name_or_path
    p = STORE / f"{name}.py"
    return _parse(p) if p.exists() else None


def is_component(path) -> bool:
    return isinstance(path, str) and path.startswith(PREFIX)


def by_field() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for c in all_components():
        out.setdefault(c.field, []).append(c.path)
    return out


def define(name: str, field: str, class_name: str, code: str, description: str = "",
           csv_path=None, target: str | None = None, overwrite: bool = False) -> tuple[bool, str]:
    """Validate and register. Returns (ok, message). Never raises on bad input."""
    if not re.fullmatch(r"[a-z][a-z0-9_]{2,40}", name or ""):
        return False, "name must be snake_case, 3-40 chars, starting with a letter"
    if field not in FIELDS:
        return False, f"field must be one of {FIELDS}"
    if get(name) and not overwrite:
        return False, f"component '{name}' already exists (pass overwrite=True to replace)"
    comp = Component(name=name, field=field, class_name=class_name,
                     description=description or "", code=code or "")
    problems = _static_problems(comp.code, class_name)
    if problems:
        return False, "REJECTED (static): " + "; ".join(problems)
    X, y = _sample(csv_path, target)
    problems = _behavior_problems(comp, X, y)
    if problems:
        return False, "REJECTED (behavior): " + "; ".join(problems)
    STORE.mkdir(parents=True, exist_ok=True)
    (STORE / f"{name}.py").write_text(_header(comp) + "\n" + comp.code, encoding="utf-8")
    return True, (f"OK: component '{name}' registered as {comp.path} in field '{field}' "
                  f"(validated on {len(X)} rows)")


def remove(name: str) -> bool:
    p = STORE / f"{name}.py"
    if p.exists():
        p.unlink()
        return True
    return False
