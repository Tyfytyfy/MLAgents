"""Kanoniczne ścieżki repozytorium.

Jedyne miejsce, w którym zapisany jest układ katalogów — skrypty w experiments/
i analysis/ importują stąd, zamiast sklejać ścieżki z Path(__file__).parent.
Kolejna zmiana układu = zmiana tylko tego pliku.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# --- dane wejściowe ---
DATA_DIR       = PROJECT_ROOT / "data"
SUITES_DIR     = DATA_DIR / "suites"
SUITE_MGR26    = SUITES_DIR / "mgr_26"      # 29 zbiorów z pracy mgr: config.yaml + csv
SUITE_EXCLUDED = SUITES_DIR / "_excluded"   # zbiory odrzucone przez dataset_tools/update_reference_metrics.py
SUITE_CC18     = SUITES_DIR / "cc18"        # OpenML-CC18, 72 zadania klasyfikacyjne (study 99)
SUITE_CTR23    = SUITES_DIR / "ctr23"       # OpenML-CTR23, 35 zadań regresyjnych (study 353)
RAW_DATA_DIR   = DATA_DIR / "raw"           # surowe csv bez config.yaml

# --- wyniki ---
RESULTS_DIR          = PROJECT_ROOT / "results"
AGENT_SOLUTIONS_DIR  = RESULTS_DIR / "agent" / "solutions"       # kod + metryki per iteracja (przebieg 1)
AGENT_SOLUTIONS_RUN2 = RESULTS_DIR / "agent" / "solutions_run2"  # przebieg 2
AGENT_TABLES_DIR     = RESULTS_DIR / "agent" / "tables"          # benchmark_results_*.xlsx (przebieg 1)
AGENT_TABLES_RUN2    = RESULTS_DIR / "agent" / "tables_run2"     # przebieg 2
AUTOML_TABLES_DIR    = RESULTS_DIR / "automl" / "tables"         # TabPFN / AutoGluon / FLAML / H2O / Optuna
AUTOML_MODELS_DIR    = RESULTS_DIR / "automl" / "autogluon_models"
AUTOML_CHECKPOINT    = RESULTS_DIR / "automl_checkpoint.db"
CHARTS_DIR           = RESULTS_DIR / "charts"
COMPARISONS_DIR      = RESULTS_DIR / "comparisons"

ENV_FILE = PROJECT_ROOT / ".env"
