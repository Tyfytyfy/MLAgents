"""Tool: define_component - the generator writes a sklearn-compatible class, the framework
validates it, appends it to the IMPORTS section of the working code and registers it.

Why a tool and not just "write the class in ALGORITHM_SELECTION": (1) validation with a
reason on failure, on this dataset's rows, before quick_eval spends a run on it; (2) the
class is persisted in mlagents/components/store and becomes a value of the surrogate
search space, so what the LLM invents here is searched deterministically elsewhere.
"""

import re

from mlagents.components.registry import define, get
from mlagents.tools.impl.code_tools import _section_re
from mlagents.tools.registry import Tool, register


def define_component(state, name: str, field: str, class_name: str, code: str,
                     description: str = "") -> str:
    target = (state.get("target_analysis") or {}).get("target_variable") or state.get("target_column")
    ok, msg = define(name, field, class_name, code, description,
                     csv_path=state.get("data_file_path"), target=target, overwrite=True)
    if not ok:
        return msg
    comp = get(name)
    working = state.get("working_code") or ""
    pattern = _section_re("IMPORTS")
    m = pattern.search(working)
    if not m:
        return msg + " (working code has no IMPORTS section - paste the class yourself)"
    body = m.group(2)
    marker = f"# component: {name}"
    block = f"\n{marker}\n{comp.code.strip()}\n"
    if marker in body:
        body = re.sub(rf"\n{re.escape(marker)}\n.*?(?=\n# component: |\Z)", block.rstrip("\n"), body, flags=re.S)
    else:
        body = body.rstrip("\n") + "\n" + block
    updated = pattern.sub(lambda mm: mm.group(1) + body + mm.group(3), working, count=1)
    try:
        compile(updated, "<working>", "exec")
    except SyntaxError as exc:
        return f"REJECTED: working code does not compile with the class added (line {exc.lineno}: {exc.msg})"
    state["working_code"] = updated
    state.setdefault("edit_history", []).append({"section": "IMPORTS", "component": name})
    usage = {
        "scaler": f"use it as a pipeline step: ('scaler', {class_name}())",
        "selector": f"use it as a pipeline step: ('selector', {class_name}())",
        "sampler": f"use it as a pipeline step before the classifier: ('sampler', {class_name}())",
        "model": f"use it as the classifier: ('classifier', {class_name}())",
        "decision": f"wrap the whole pipeline: model = {class_name}(estimator=ImbPipeline(...))",
    }[field]
    return (f"{msg} Class {class_name} is now defined in IMPORTS of the working code; {usage}. "
            f"Then quick_eval.")


register(Tool(
    "define_component",
    "Defines a NEW reusable pipeline component as a sklearn-compatible class: a transformer "
    "(field 'scaler' or 'selector': fit/transform), a sampler ('sampler': fit_resample, acts on "
    "training rows only), a classifier ('model': fit/predict/predict_proba) or a decision rule "
    "wrapping the whole pipeline ('decision': __init__(self, estimator=None), fit/predict/"
    "predict_proba - e.g. per-class probability weights or thresholds tuned on out-of-fold "
    "predictions). The class must subclass sklearn.base.BaseEstimator, store every __init__ "
    "argument as an attribute of the same name, import only numpy/pandas/sklearn/imblearn/scipy. "
    "It is validated on this dataset's rows and rejected with a reason if it fails. On success "
    "the class is added to the IMPORTS section and can be used in ALGORITHM_SELECTION.",
    {"name": {"type": "string", "description": "snake_case identifier, e.g. class_prior_adjust"},
     "field": {"type": "string", "enum": ["scaler", "selector", "sampler", "model", "decision"]},
     "class_name": {"type": "string", "description": "name of the class defined in code"},
     "code": {"type": "string", "description": "full Python source defining the class (with its imports)"},
     "description": {"type": "string", "description": "one sentence: what it does and why for this dataset"}},
    define_component, required=["name", "field", "class_name", "code"]))
