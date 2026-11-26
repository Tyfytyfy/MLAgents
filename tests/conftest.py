import os
import sys
from pathlib import Path

# .env wlacza LangSmith; testy nie moga wysylac promptow na zewnatrz
for _k in ("LANGCHAIN_TRACING_V2", "LANGSMITH_TRACING"):
    os.environ[_k] = "false"

# testy uruchamiane z dowolnego katalogu widza pakiety mlagents i analysis
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
