import sys
from pathlib import Path

# testy uruchamiane z dowolnego katalogu widza pakiety mlagents i analysis
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
