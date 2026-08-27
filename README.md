# MLAgents

Wieloagentowy system automatycznej syntezy potoków uczenia maszynowego (LangGraph + LLM).
Dla zadanego zbioru danych i celu użytkownika system sam analizuje dane, generuje kod ML,
uruchamia go, debuguje błędy i iteracyjnie ulepsza rozwiązanie, wybierając strategię poprawy
przez Thompson Sampling.

Baza: J. Kuźniar, *System automatycznej syntezy potoków uczenia maszynowego z kontrolą
adaptacyjną, oparty na architekturze wieloagentowej* (2026).
Plan rozszerzenia do publikacji: [docs/plan_publikacji_MLAgents.md](docs/plan_publikacji_MLAgents.md).

## Układ repozytorium

```
mlagents/              rdzeń systemu (pakiet importowalny)
  workflow.py          graf LangGraph: węzły, routing, ekstraktory wyników
  state.py             MLState + typy komunikatów między agentami
  paths.py             kanoniczne ścieżki repo — jedyne miejsce z układem katalogów
  agents/              węzły grafu (*_agent_node)
  agent_utils/         prompty i buildery stanu zwrotnego dla agentów
  utils/               parsowanie odpowiedzi LLM, profilowanie danych, bandyta

experiments/           uruchamianie eksperymentów
  run_agent.py         benchmark naszego systemu na zestawie zbiorów
  run_blood_kidney.py  wąski przebieg (blood_ldr, kidney) + raport markdown
  baselines/           systemy odniesienia: TabPFN, AutoGluon, FLAML, H2O, Optuna
  dataset_tools/       generowanie config.yaml (cel, target, opis) i metryk referencyjnych
  lib/                 zapis wyników do Excela, wersjonowanie rozwiązań w gicie

analysis/              analiza wyników (nic nie uruchamia modeli)
  stat_tests.py        Wilcoxon + Scott-Knott, per-mean i per-fold
  stability_table.py   tabele stabilności (LaTeX + Markdown)
  results_compare.py   porównania agent vs baseline (Excel)
  run_automl_comparisons.py, compare_results.py, diff_comparer.py, chart.py, dataset_info.py

data/                  (poza gitem, poza config.yaml)
  suites/mgr_26/       29 zbiorów z pracy mgr: config.yaml + csv
  suites/cc18/         OpenML-CC18, 72 zadania klasyfikacyjne (plan publikacji, B2)
  suites/ctr23/        OpenML-CTR23, 35 zadań regresyjnych (plan publikacji, B2)
  suites/_excluded/    zbiory odrzucone przez dataset_tools/update_reference_metrics.py
  raw/                 surowe csv bez config.yaml

results/               (poza gitem) wyniki uruchomień
  agent/solutions/     wygenerowany kod + metryki per iteracja (przebieg 1)
  agent/solutions_run2/  przebieg 2
  agent/tables/        benchmark_results_*.xlsx (przebieg 1), tables_run2/ dla przebiegu 2
  automl/tables/       wyniki systemów odniesienia
  charts/, comparisons/

docs/                  plan publikacji, dokumentacja
archive/               kod z etapu pracy mgr, nieużywany przez obecny system
```

## Uruchamianie

Wymaga `.env` (wzór w `.env.example`) oraz zależności z `requirements.txt`.
Skrypty uruchamiaj jako moduły z katalogu głównego repo:

```bash
python -m experiments.run_agent                  # benchmark systemu agentowego
python -m experiments.baselines.run_automl       # AutoGluon / FLAML / H2O / Optuna (z checkpointem SQLite)
python -m experiments.baselines.run_tabpfn       # TabPFN
python -m analysis.stat_tests                    # testy statystyczne na zebranych wynikach
python -m analysis.stability_table               # tabele stabilności
```

Pobranie zestawów zbiorów z OpenML (wznawialne, pomija to, co już jest):

```bash
python -m experiments.dataset_tools.fetch_openml_suite cc18
python -m experiments.dataset_tools.fetch_openml_suite ctr23
python -m experiments.dataset_tools.fetch_openml_suite cc18 --max-cells 5000000   # bez zbiorów obrazowych
```

Graf jest też wystawiony dla LangGraph Studio przez `langgraph.json` (`data_workflow`).

## Przepływ w grafie

```
data_agent → target_agent → feature_agent → code_generator_agent → code_executor_agent
                                                                     ├─ błąd     → debugger_agent → (retry / eskalacja)
                                                                     └─ sukces   → validation_agent
                                                                                     ├─ passed  → END (lub gałąź wyjaśnień)
                                                                                     └─ failed  → improvement_agent → skok wstecz
```

`improvement_agent` wybiera strategię poprawy (`HYPERPARAMETERS`, `ALGORITHM_SELECTION`,
`feature_selection`, `scaling_method`, `encoding_method`, `class_balancing`) przez Thompson
Sampling — [mlagents/utils/thompson_bandit.py](mlagents/utils/thompson_bandit.py). To jest
miejsce, które plan publikacji zastępuje kontrolerem kontekstowym (LinTS/LinUCB na metacechach).

## Konwencje

- Ścieżki bierz z `mlagents.paths`, nie sklejaj ich z `Path(__file__).parent`.
- Nowy zestaw zbiorów = nowy katalog w `data/suites/` + wpis w `mlagents/paths.py`.
- Nowy przebieg eksperymentu = nowy katalog wyjściowy w `results/`, nie kopia skryptu.
