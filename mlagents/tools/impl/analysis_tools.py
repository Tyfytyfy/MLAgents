"""Tools that let the agent look at the data and at its own errors.

Measured motivation (steel, Sonnet, 8 iterations): the generator knew "3->0: 105 confusions"
but could not look at those 105 rows; it also asked for `Pixels_Areas` when the column is
called `V5`, burning 8 tool calls on blind inspection. An optimiser never asks "what do the
misclassified rows have in common?" - a language model with domain knowledge can, if it can
see them.

Workspace (built lazily, cached in state["data_workspace"]):
  df       - the raw frame after the same target-NaN drop as the generated code
  y_true / y_pred / correct - out-of-fold predictions of the BEST solution so far
             (oof_iteration_<k>.csv written by the evaluation template), joined by row
  meanings - column meanings parsed from the dataset description

query_data runs a read-only pandas expression in a sandbox (AST whitelist, no imports,
no I/O), output capped. inspect_errors is the ready-made question for one confusion pair.
"""

import ast
import os
import re

import numpy as np
import pandas as pd

from mlagents.tools.registry import Tool, register

MAX_ROWS = 30
MAX_CHARS = 2500

ALLOWED_NAMES = {"df", "np", "pd", "X", "True", "False", "None"}
DENIED_ATTRS = {"to_csv", "to_pickle", "to_parquet", "to_sql", "to_hdf", "to_excel", "to_json",
                "read_csv", "read_pickle", "eval", "exec", "system", "popen", "open"}
ALLOWED_CALL_NAMES = {"abs", "len", "min", "max", "sum", "round", "sorted", "list", "dict",
                      "set", "range", "float", "int", "str", "bool", "enumerate", "zip"}


# ---------------------------------------------------------------- workspace

def _solutions_dir(state) -> str | None:
    try:
        from mlagents.agents.code_execution_agent import get_solutions_dir
        return get_solutions_dir(state)
    except Exception:
        return None


def _target(state) -> str | None:
    return ((state.get("target_analysis") or {}).get("target_variable")
            or state.get("target_column"))


def _parse_meanings(description: str, columns: list[str]) -> dict[str, str]:
    """'V5: Pixels_Areas' style pairs whose key is an actual column."""
    out = {}
    cols = set(columns)
    for m in re.finditer(r"(?<![\w-])([A-Za-z_][\w.-]*)\s*[:=]\s*([A-Za-z_][\w /()-]{1,60})", description or ""):
        key, meaning = m.group(1), m.group(2).strip().rstrip(".,;")
        if key in cols and key not in out and meaning.lower() != key.lower():
            out[key] = meaning
    return out


def build_workspace(state) -> dict:
    ws = state.get("data_workspace")
    best = state.get("current_best_solution") or {}
    best_it = best.get("iteration")
    if ws and ws.get("oof_iteration") == best_it and ws.get("source") != "quick":
        return ws

    target = _target(state)
    df = pd.read_csv(state["data_file_path"])
    if target in df.columns:
        df = df.dropna(subset=[target]).reset_index(drop=True)
        labels = sorted(df[target].astype(str).unique())
        code_of = {lab: i for i, lab in enumerate(labels)}
        df["y_true"] = df[target].astype(str).map(code_of)
    else:
        labels, code_of = [], {}

    note, source = "", "full"
    oof_path = None
    sol_dir = _solutions_dir(state)
    if best_it is not None and sol_dir:
        cand = os.path.join(sol_dir, f"oof_iteration_{best_it}.csv")
        if os.path.exists(cand):
            oof_path = cand
    if oof_path is None and sol_dir and os.path.exists(os.path.join(sol_dir, "oof_quick.csv")):
        oof_path, source = os.path.join(sol_dir, "oof_quick.csv"), "quick"
    if oof_path:
        oof = pd.read_csv(oof_path)
        if oof["row"].max() < len(df) and (source == "quick" or len(oof) == len(df)):
            df.loc[oof["row"].to_numpy(), "y_pred"] = oof["y_pred"].to_numpy()
            df["correct"] = (df["y_true"] == df["y_pred"]).astype(int)
            if source == "quick":
                note = (f"predictions from quick_eval (3 folds, {len(oof)} sampled rows) - indicative; "
                        f"the full 10-fold predictions replace them after the first evaluation")
        else:
            note = (f"OOF rows ({len(oof)}) do not match the frame ({len(df)}) - the best code "
                    f"drops or adds rows; y_pred not attached")
    else:
        note = "no out-of-fold predictions yet (no evaluated solution) - y_pred not available"

    ws = {"df": df, "target": target, "labels": labels, "oof_iteration": best_it, "source": source,
          "meanings": _parse_meanings(state.get("dataset_description", ""),
                                      [c for c in df.columns if c not in ("y_true", "y_pred", "correct")]),
          "note": note}
    state["data_workspace"] = ws
    return ws


# ---------------------------------------------------------------- sandbox

def _check_expression(expr: str) -> str | None:
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        return f"syntax error: {exc.msg}"
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Await, ast.Yield, ast.NamedExpr)):
            return "imports and statements are not allowed"
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("_") or node.attr in DENIED_ATTRS:
                return f"attribute '{node.attr}' is not allowed"
        if isinstance(node, ast.Name):
            if node.id.startswith("_"):
                return f"name '{node.id}' is not allowed"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id not in ALLOWED_CALL_NAMES:
                return f"call to '{node.func.id}' is not allowed (use methods on df / np / pd)"
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    lambda_args = {a.arg for n in ast.walk(tree) if isinstance(n, ast.Lambda) for a in n.args.args}
    comp_vars = {t.id for n in ast.walk(tree) if isinstance(n, ast.comprehension)
                 for t in ast.walk(n.target) if isinstance(t, ast.Name)}
    unknown = names - ALLOWED_NAMES - ALLOWED_CALL_NAMES - lambda_args - comp_vars
    if unknown:
        return f"unknown name(s): {sorted(unknown)} - only df, np, pd are available"
    return None


def _render(result) -> str:
    if isinstance(result, pd.DataFrame):
        text = result.head(MAX_ROWS).to_string(max_cols=16, float_format=lambda v: f"{v:.4g}")
        if len(result) > MAX_ROWS:
            text += f"\n... ({len(result)} rows, showing {MAX_ROWS})"
    elif isinstance(result, pd.Series):
        text = result.head(MAX_ROWS).to_string(float_format=lambda v: f"{v:.4g}")
        if len(result) > MAX_ROWS:
            text += f"\n... ({len(result)} values, showing {MAX_ROWS})"
    else:
        text = str(result)
    return text if len(text) <= MAX_CHARS else text[:MAX_CHARS] + "\n... (truncated)"


def query_data(state, expression: str) -> str:
    ws = build_workspace(state)
    problem = _check_expression(expression or "")
    if problem:
        return f"REJECTED: {problem}"
    df = ws["df"]
    try:
        result = eval(compile(ast.parse(expression, mode="eval"), "<query>", "eval"),  # noqa: S307 - AST-checked
                      {"__builtins__": {k: __builtins__[k] if isinstance(__builtins__, dict) else getattr(__builtins__, k)
                                        for k in ALLOWED_CALL_NAMES}, "np": np, "pd": pd},
                      {"df": df, "X": df})
    except Exception as exc:
        return f"ERROR: {type(exc).__name__}: {str(exc)[:200]}"
    head = ""
    if ws["note"] and ("y_pred" in expression or "correct" in expression):
        head = f"note: {ws['note']}\n"
    return head + _render(result)


# ---------------------------------------------------------------- ready-made questions

def column_meanings(state) -> str:
    ws = build_workspace(state)
    df = ws["df"]
    feats = [c for c in df.columns if c not in ("y_true", "y_pred", "correct", ws["target"])]
    lines = [f"{len(feats)} feature columns; target '{ws['target']}' with classes "
             f"{dict(enumerate(ws['labels']))} (y_true / y_pred use these codes)"]
    for c in feats:
        s = df[c]
        kind = ("binary" if s.nunique() == 2 else "categorical/ordinal" if s.nunique() <= 10
                else "numeric" if pd.api.types.is_numeric_dtype(s) else "text")
        meaning = ws["meanings"].get(c)
        lines.append(f"  {c:<28} {kind:<19} unique={s.nunique():<5}" + (f" meaning: {meaning}" if meaning else ""))
    if not ws["meanings"]:
        desc = (state.get("dataset_description") or "").strip()
        if desc:
            lines.append("no 'column: meaning' pairs found in the description; description head:")
            lines.append("  " + desc[:900].replace("\n", " "))
    lines.append("Extra columns available in query_data: y_true, y_pred, correct (out-of-fold, best solution).")
    return "\n".join(lines)


def _resolve_class(ws: dict, value) -> int | None:
    labels = ws["labels"]
    s = str(value)
    if s in labels:
        return labels.index(s)
    try:
        code = int(s)
        return code if 0 <= code < len(labels) else None
    except ValueError:
        return None


def inspect_errors(state, true_class, pred_class) -> str:
    ws = build_workspace(state)
    df = ws["df"]
    if "y_pred" not in df.columns:
        return f"no out-of-fold predictions available: {ws['note']}"
    head = f"note: {ws['note']}\n" if ws.get("source") == "quick" else ""
    t, p = _resolve_class(ws, true_class), _resolve_class(ws, pred_class)
    if t is None or p is None:
        return f"unknown class; classes are {dict(enumerate(ws['labels']))}"
    feats = [c for c in df.columns
             if c not in ("y_true", "y_pred", "correct", ws["target"]) and pd.api.types.is_numeric_dtype(df[c])]
    wrong = df[(df.y_true == t) & (df.y_pred == p)]
    right = df[(df.y_true == t) & (df.y_pred == t)]
    other = df[(df.y_true == p) & (df.y_pred == p)]
    if len(wrong) == 0:
        return f"no rows with y_true={t} predicted as {p}"
    rows = []
    for c in feats:
        sd = df[c].std()
        if not sd or np.isnan(sd):
            continue
        d_right = (wrong[c].mean() - right[c].mean()) / sd if len(right) else np.nan
        d_other = (wrong[c].mean() - other[c].mean()) / sd if len(other) else np.nan
        rows.append((c, d_right, d_other, wrong[c].median(), right[c].median() if len(right) else np.nan,
                     other[c].median() if len(other) else np.nan))
    rows.sort(key=lambda r: -abs(r[1]) if not np.isnan(r[1]) else 0)
    lab = ws["labels"]
    out = [head + f"{len(wrong)} rows of class {t} ('{lab[t]}') predicted as {p} ('{lab[p]}'); "
           f"{len(right)} rows of class {t} predicted correctly; {len(other)} rows of class {p} correct.",
           "Features where the misclassified rows differ most from the correctly classified rows of "
           "their own class (standardised mean difference; negative = misclassified rows are lower):",
           f"  {'feature':<26}{'vs own class':>13}{'vs class ' + str(p):>13}   medians: wrong / own / other"
           + ("   meaning" if ws["meanings"] else "")]
    for c, d1, d2, m1, m2, m3 in rows[:8]:
        meaning = ws["meanings"].get(c, "")
        out.append(f"  {c:<26}{d1:>+13.2f}{d2:>+13.2f}   {m1:.4g} / {m2:.4g} / {m3:.4g}"
                   + (f"   {meaning}" if meaning else ""))
    top = [r[0] for r in rows[:5]]
    out.append("Examples of misclassified rows (top features):")
    out.append(wrong[top].head(5).to_string(float_format=lambda v: f"{v:.4g}"))
    out.append("Reading: a large |vs own class| and small |vs class p| means these rows look like class p "
               "on that feature - a candidate for a derived feature or a decision rule; "
               "use query_data for anything more specific.")
    return "\n".join(out)


register(Tool("column_meanings",
              "Lists every feature column with its type, number of unique values and - when the "
              "dataset description defines it - its meaning (e.g. V5 = Pixels_Areas). Also lists the "
              "class codes used by y_true / y_pred. Call this before inspecting or deriving features.",
              {}, column_meanings))
register(Tool("query_data",
              "Runs a read-only pandas expression on the data frame `df` (raw features + target, plus "
              "y_true, y_pred, correct from the best solution's out-of-fold predictions). Examples: "
              "\"df.groupby('y_true')[['V5','V8']].median()\", "
              "\"df[(df.y_true==3)&(df.y_pred==0)].describe()\", "
              "\"df.assign(r=df.V8/df.V5).groupby('correct').r.median()\". "
              "Only df, np, pd are available; no imports, no writing; output capped at 30 rows.",
              {"expression": {"type": "string", "description": "pandas expression over df"}},
              query_data, required=["expression"]))
register(Tool("inspect_errors",
              "For one confusion pair (true class -> predicted class) of the best solution: which "
              "features make the misclassified rows differ from correctly classified rows of the same "
              "class, whether they resemble the predicted class instead, and example rows. Classes as "
              "codes (see column_meanings) or original labels.",
              {"true_class": {"type": "string", "description": "true class code or label"},
               "pred_class": {"type": "string", "description": "predicted class code or label"}},
              inspect_errors, required=["true_class", "pred_class"]))
