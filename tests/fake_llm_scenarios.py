"""Atrapa modelu ze scenariuszami: rolę rozpoznaje po treści promptu, zachowanie po nazwie modelu.

fake-good      wszystko poprawnie                  fake-badjson   data_agent zwraca zepsuty JSON
fake-list      feature_agent zwraca listę          fake-bug       pierwszy kod pada, debugger naprawia
fake-broken    kod pada zawsze                     fake-leak      etykieta wchodzi do cech
fake-ignore    koder ignoruje skaler z planu       fake-empty     generator zwraca pustą treść
fake-down      serwer odpowiada 503 (awaria infrastruktury)
fake-noalgo    target_agent bez listy algorytmów (plan niezdatny)
"""

import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CODE = '''# === IMPORTS_START ===
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
# === IMPORTS_END ===
# === DATA_LOADING_START ===
data = pd.read_csv('data.csv')
# === DATA_LOADING_END ===
# === FEATURE_ENGINEERING_START ===
y = data['__T__']
X = data.drop(columns=['__T__'])
X = X.apply(lambda c: c if pd.api.types.is_numeric_dtype(c) else c.astype('category').cat.codes)
__LEAK__
# === FEATURE_ENGINEERING_END ===
# === DATA_SPLITTING_START ===
# === DATA_SPLITTING_END ===
# === SCALING_START ===
scaler = __SC__()
# === SCALING_END ===
# === ALGORITHM_SELECTION_START ===
# === ALGORITHM_SELECTION_END ===
# === HYPERPARAMETERS_START ===
__BUG__
model = Pipeline([('imp', SimpleImputer()), ('sc', scaler), ('clf', LogisticRegression(max_iter=300, random_state=42))])
# === HYPERPARAMETERS_END ===
# === MODEL_TRAINING_START ===
# === MODEL_TRAINING_END ===
# === PREDICTION_START ===
# === PREDICTION_END ===
# === FEATURE_IMPORTANCE_START ===
# === FEATURE_IMPORTANCE_END ===
'''
REQUESTS: list[dict] = []
MODELS = ["fake-good", "fake-badjson", "fake-list", "fake-bug", "fake-broken", "fake-leak", "fake-ignore",
          "fake-empty", "fake-down", "fake-noalgo"]


def code(target: str, scaler="RobustScaler", bug=False, leak=False) -> str:
    return (CODE.replace("__T__", target).replace("__SC__", scaler)
            .replace("__BUG__", "undefined_function_xyz()" if bug else "")
            .replace("__LEAK__", "X['leak'] = pd.factorize(y)[0]" if leak else ""))


def answer(model: str, prompt: str) -> str:
    def wrap(obj):
        return "```json\n" + json.dumps(obj) + "\n```"
    m = re.search(r"Target Variable: (\S+)|data\['(\w+)'\]", prompt)
    target = next((g for g in (m.groups() if m else ()) if g), "class")
    if "expert Python Machine Learning Debugger" in prompt:
        return wrap({"generated_code": code(target, bug=model == "fake-broken"), "description": "fix"})
    if "Your task is to create an ML pipeline" in prompt:
        if model == "fake-empty":
            return ""
        found = re.search(r"Scaling Method: (\w+)", prompt)
        scaler = found.group(1) if found else "StandardScaler"
        return wrap({"generated_code": code(
            target, "StandardScaler" if model == "fake-ignore" else scaler,
            bug=model in ("fake-bug", "fake-broken"), leak=model == "fake-leak"),
            "pipeline_code": "x", "model_code": "x"})
    if "choose different" in prompt or "Add a class balancing" in prompt:       # feature_agent w pętli
        return wrap({"encoding_method": "codes", "scaling_method": "StandardScaler", "features_to_drop": [],
                     "preprocessing_steps": ["scale"]})
    if "new_hyperparameters_code" in prompt or "optuna_implementation" in prompt:
        return wrap({"new_imports": "", "new_hyperparameters_code":
                     "model = Pipeline([('imp', SimpleImputer()), ('sc', StandardScaler()), "
                     "('clf', LogisticRegression(C=0.5, max_iter=300, random_state=42))])"})
    if "Plan feature engineering" in prompt:
        if model == "fake-list":
            return "[1, 2]"
        return wrap({"feature_plan": f"PLAN-TEXT-{model}", "preprocessing_steps": ["scale"], "encoding_method": "codes",
                     "scaling_method": "RobustScaler", "features_to_drop": []})
    if "recommended_algorithms" in prompt:
        if model == "fake-noalgo":
            return wrap({"target_variable": "class", "problem_type": "classification", "target_analysis": "x",
                         "recommended_algorithms": "LogisticRegression"})
        return wrap({"target_variable": "class", "problem_type": "classification", "target_analysis": "x",
                     "primary_metric": "roc_auc", "metric_direction": "maximize", "target_value": None,
                     "metric_reasoning": "x", "secondary_metrics": [], "recommended_algorithms": [
                         {"name": "LogisticRegression", "reason": "x", "import": "x", "model_code": "x"}]})
    if "brief description of the dataset" in prompt:
        if model == "fake-badjson":
            return '```json\n{"profile": "ucięte...'
        return wrap({"profile": "p", "columns": ["a"], "types": "t", "missing": "none", "outliers": "o",
                     "class_balance": "b", "signal": "s", "linearity": "l"})
    return "analysis text"


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):                 # /v1/models: lista modeli jak w Ollamie
        data = json.dumps({"object": "list", "data": [{"id": m} for m in MODELS]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        REQUESTS.append(body)
        model = body["model"]
        if model == "fake-down":
            self.send_response(503)
            self.end_headers()
            return
        text = answer(model, "\n".join(str(m["content"]) for m in body["messages"]))
        data = json.dumps({"id": "f", "object": "chat.completion", "created": 0, "model": model, "choices": [
            {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


def start() -> tuple[ThreadingHTTPServer, str]:
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/v1"
