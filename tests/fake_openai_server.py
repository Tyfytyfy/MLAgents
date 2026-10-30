"""Atrapa serwera zgodnego z OpenAI do testu wdrozenia bez GPU i bez kosztow.

Odpowiada na /v1/chat/completions stala odpowiedzia, a tresc kazdego zapytania dopisuje do
pliku (FAKE_LOG), zeby test mogl sprawdzic, co petla naprawde wysyla (model, temperatura,
reasoning_effort). Uzycie: python tests/fake_openai_server.py [port]

FAKE_API_KEY udaje llama-server z --api-key: /v1/* bez naglowka Bearer daje 401,
/health odpowiada bez klucza.
"""

import json
import os
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer

LOG = os.getenv("FAKE_LOG", "/tmp/fake_openai_requests.jsonl")
KEY = os.getenv("FAKE_API_KEY", "")


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"ok")

    def do_POST(self):
        if KEY and self.headers.get("Authorization") != f"Bearer {KEY}":
            self.send_response(401)
            self.end_headers()
            return
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps({"path": self.path, "body": body}) + "\n")
        out = {"id": "fake", "object": "chat.completion", "created": 0, "model": body.get("model"),
               "choices": [{"index": 0, "finish_reason": "stop",
                            "message": {"role": "assistant", "content": "x = 42"}}],
               "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    HTTPServer(("0.0.0.0", int(sys.argv[1]) if len(sys.argv) > 1 else 8000), Handler).serve_forever()
