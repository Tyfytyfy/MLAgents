# M8: informacje do odtwarzalności (artykuł PAR)

Zebrane 12.12.2026 z repozytorium i danych przebiegów. Bez nowych uruchomień. Odnośniki:
- **[G]** to główne repo `MLAgents` (gałąź `worldcist`);
- **[ENF]** to worktree `MLAgents_enf` (gałąź `par-enf`).

Kod eksperymentu E to commit `eb5dcb9` (6.12.2026, na bazie `c54f738`). Od `eb5dcb9` do HEAD gałęzi `par-enf` katalogi
`mlagents/` i `experiments/worldcist/` się nie zmieniły (`git diff --stat eb5dcb9 HEAD`). Numery linii podane niżej
obowiązują więc w obu wersjach.

Dane spoza repo odczytano 13.12.2026 z serwera GPU (172.16.15.22) i VM z pętlą (172.16.15.29), tylko do odczytu.

---

## A. Środowisko i uruchomienie

### 1. Silnik inferencji

- **Ollama** na zdalnym serwerze GPU. Pętla działa na osobnej VM bez GPU (CPU) i łączy się z Ollamą przez tunel SSH
  oraz bramę TCP w kontenerze. API zgodne z OpenAI, klient `langchain_openai.ChatOpenAI`.
  - Wywołanie i nakładka z bramą: [ENF] `experiments/par/server/wc_enf.sh` (`-f deploy/compose.remote-llm.yml`),
    [ENF] `deploy/compose.remote-llm.yml`, [ENF] `deploy/ollama-tunnel.env.example`, [ENF] `deploy/README.md`
    (sekcja „Wariant Ollama przez tunel SSH”).
  - Klient: [ENF] `mlagents/llm.py`, `get_llm`, l. 134–180.
- **Runner** według `/api/tags` (pole `details.runner` w [G] `results/par/enf/{on,off}/models.jsonl`): `llamacpp` dla
  Qwen3.8 i `ggml` dla North. Oba to wewnętrzne silniki Ollamy, format GGUF.
- **Wersja Ollamy.** Protokół WorldCIST podaje **Ollama 0.40.7** ([G] `docs/worldcist/protokol.md` §2;
  [G] `docs/worldcist/wyniki_podsumowanie.md`, tabela „Parametry”). Dla E protokół PAR kazał ją zapisać przed startem
  ([G] `par_automation/protokol_v2.md` §6.3, „Przed startem”, pkt 1). Wpis w §13 z 6.12 zapisuje jednak tylko skróty
  wag, a wersji nie podaje. **Potwierdzone (odczytane na serwerze GPU 172.16.15.22, 13.12.2026, za zgodą autora):** Ollama **0.40.7** w kontenerze podman `ollama` (obraz
  `docker.io/ollama/ollama:latest`, digest obrazu `sha256:2e6cc92f…`). Kontener działa nieprzerwanie od 21.10.2026,
  więc w czasie E była ta sama wersja. Modele w tym kontenerze mają te same digesty co w `models.jsonl` z E.
- **Okno kontekstu.** Serwer ma `OLLAMA_CONTEXT_LENGTH=32768` (ustawia administrator, [G] `docs/worldcist/protokol.md`
  §2, [G] `docs/worldcist/uruchomienie.md` §2). Klient go nie ustawia ([ENF] `deploy/README.md`). Dla E nie zapisano
  `num_ctx` ani `OLLAMA_NUM_PARALLEL`. **Stan (odczytane na serwerze GPU 172.16.15.22, 13.12.2026, za zgodą autora):** w środowisku kontenera `ollama` nie ma ani
  `OLLAMA_CONTEXT_LENGTH`, ani `OLLAMA_NUM_PARALLEL` (jest tylko `OLLAMA_HOST=0.0.0.0:11434`), a Modelfile modeli nie
  ustawiają `num_ctx`. Działały więc wartości domyślne Ollamy 0.40.7; wartość 32768 z dokumentacji WorldCIST nie jest
  ustawiona w kontenerze. Najdłuższe wywołanie w E (wejście + wyjście z `events.jsonl`) miało 30 668 tokenów (North)
  i 18 833 (Qwen3.8), bez oznak ucięcia.
- **Parametry klienta** ([ENF] `experiments/worldcist/cross_replay.py`, l. 33–40 i `isolate`, l. 55–66):
  - limit odpowiedzi 16 384 tokeny (`LOCAL_MAX_TOKENS`), 1 ponowienie;
  - `reasoning_effort=none`, czyli bez myślenia (Ollama mapuje to na `think=false`);
  - `MLAGENTS_LOCAL_ONLY=1`.
  - Wartości zgadzają się z `events.jsonl`: `"reasoning": "none"`, `"temperature": 0.7`.
- **Plik `docker-compose.yml`.** Usługa `vllm` (`vllm/vllm-openai:v0.32.0`) w tym pliku **nie była używana** w E. Nakładka
  `compose.remote-llm.yml` podmienia ją na bramę TCP do Ollamy.

### 2. Kwantyzacja 4-bit

Źródło: [G] `results/par/enf/{on,off}/models.jsonl`, pole `served`. Odpowiedź `/api/tags` Ollamy zapisuje
`cross_replay.py`, `check_served`, l. 72–88. Skróty wag są identyczne w obu ramionach i zgadzają się z M i R
([G] `par_automation/protokol_v2.md` §13, wpis 6.12).

| Rola w E | Model (tag Ollamy) | Digest | Format / kwantyzacja | Parametry | Rozmiar | Rodzina | `parent_model` |
|---|---|---|---|---|---|---|---|
| wykonawca (i planista planu zamrożonego) | `qwen3.8:27b` | `aaee06c39dcf2437cde036998d960e1fc1494b8191be7cc9657d01e509097813` | GGUF, Q4_K_M | 27.3B | 17 741 872 154 B | `qwen35` | `qwen3.8:27b-q4_K_M` |
| wykonawca (i planista planu zamrożonego) | `north-mini-code-1.0:latest` | `d8b269ad5c7c7144ce104b83ce93bc3efb85e0f74e01be6be5f5d6f7ca90b60f` | GGUF, Q4_K_M | 30.5B (MoE, 3B aktywnych wg [G] `docs/worldcist/protokol.md`) | 18 593 967 008 B | `cohere2moe` | puste |

- **Metoda kwantyzacji.** Q4_K_M z llama.cpp (k-quants), czyli domyślny wariant 4-bit Ollamy. Q8 i BF16 nie
  wchodziły w grę z braku VRAM (decyzja autora z 1.11.2026, notatka projektu o GPU).
- **Qwen3.8.** `parent_model` wskazuje tag biblioteki Ollamy `qwen3.8:27b-q4_K_M`.
- **North.** Model pochodzi z **biblioteki Ollamy**: `ollama pull north-mini-code-1.0` (tag `latest`), pobrany
  1.11.2026. Potwierdzone 13.12.2026: manifest w kontenerze `ollama` na serwerze GPU 172.16.15.22 (odczyt za zgodą
  autora) jest identyczny z manifestem w rejestrze `registry.ollama.ai/v2/library/north-mini-code-1.0/manifests/latest`.
  Zgadzają się warstwa modelu (GGUF Q4_K_M,
  `sha256:2e6b0d32b7ff9d61f77d6808307db4791f487a72b22da0b28f5d4293b5729282`, 18 593 955 136 B), warstwa licencji i
  konfiguracja (`sha256:d7d22779…`). Kwantyzację wykonała więc Ollama (biblioteka), a nie my. Pusty `parent_model`
  to cecha tego wpisu w bibliotece. Żaden plik Q4_K_M z repozytoriów GGUF na Hugging Face (unsloth, Arki05, heimann,
  DevQuasar, brodatech, ji-farthing) nie ma tego skrótu. Parametry domyślne z Modelfile: `temperature 1`,
  `top_p 0.95` (pętla nadpisuje temperaturę: 0,7 w `events.jsonl`). W artykule podajemy tag biblioteki i digest
  `d8b269ad5c7c`.
- **Role w E.** Plan jest zamrożony: `plans.jsonl` i pickle skopiowane z `repeat_par` (`wc_enf.sh`, l. 9–11). W E
  **nie ma więc wywołań planisty**. W `events.jsonl` występują tylko role wykonawcy:
  - `code_generator_agent`;
  - `debugger_agent`;
  - `code_execution_agent` (analiza błędu);
  - `feature_agent` (plan cech w pętli).

  Wszystkie role używają tego samego modelu co wykonawca. Plan powstał w M na przekątnej, więc planistą był ten sam
  model ([G] `par_automation/protokol_v2.md` §6.3, „Klucze”; [G] `docs/worldcist/protokol.md` §2, „Role”).
- **Sterownik (improvement agent) nie jest modelem językowym.** Thompson z podłogą η = 0,10 i aktualizacją Bernoulliego,
  maska `feasibility_only`. Źródła: `cross_replay.py`, `NO_LLM_ROLES`, l. 96; [ENF] `mlagents/control/thompson.py`,
  `ETA = 0.10`, l. 18.
- **Ocena agentowa V1** (nie dotyczy przebiegów): Claude Opus 5.5 ([G] `par_automation/protokol_v2.md` §13, wpis 9.12).

### 3. Sprzęt

- Pętla działa na VM bez GPU (CPU) w kontenerze bez dostępu do internetu (sieć `sandbox`). Model działa na
  współdzielonym serwerze GPU z Ollamą, która trzyma w pamięci jeden model naraz. Źródła: [ENF] `deploy/README.md`;
  [G] `docs/worldcist/uruchomienie.md`, l. 3.
- VRAM „około 19–36 GB, modele do około 30B w 4 bitach”: [G] `docs/czytaj/22_kontekst_dla_agenta.md`, l. 130;
  [G] `docs/czytaj/15_program_eksperymentow.md`, l. 35. Wartość jest przybliżona, bo GPU jest współdzielone.
- Obciążenia GPU nie zapisano: VM nie ma dostępu do `nvidia-smi` hosta ([G] `par_automation/protokol_v2.md` §13,
  wpis 6.12).
- **VM z pętlą (odczytane na VM 172.16.15.29, 13.12.2026):** 16 vCPU (QEMU Virtual CPU 2.5+), 31 GiB RAM,
  Debian GNU/Linux 13 (trixie), Docker 26.1.5. Stan z dnia odczytu; konfiguracji z 6–7.12 nie zapisano, ale obraz
  ENF pochodzi z 6.12 (niżej).
- **Serwer GPU (odczytane na serwerze GPU 172.16.15.22, 13.12.2026, za zgodą autora):**
  - GPU: **NVIDIA Tesla V100S PCIe 32 GB** (GV100GL), jedna karta;
  - CPU: Intel Xeon Gold 5220R @ 2,20 GHz, 24 vCPU; RAM 62 GiB;
  - sterownik: załadowany moduł jądra **NVIDIA 580.178.04**. Pakiety zaktualizowano 4.12.2026 do 580.196.07, ale bez
    restartu (uptime 75 dni), więc w czasie E działał 580.178.04. `nvidia-smi` po tej aktualizacji nie działa;
  - CUDA: Ollama używa własnego środowiska CUDA z obrazu, biblioteki `cuda_v12` (**CUDA runtime 12.8.90**), GPU
    rozpoznane jako compute capability 7.0 (log kontenera `ollama`). Ten sam kontener obsługiwał przebiegi WorldCIST,
    więc wartość jest wspólna dla obu badań;
  - na tym samym hoście działa też systemowa Ollama (root, od 16.11) na porcie 11435 i kontener `agent-guest`.
    Czy w czasie E coś jeszcze korzystało z GPU, nie zapisano.

### 4. Prompty (ścieżki w [ENF] na `eb5dcb9`)

**Sterownik (improvement agent).** Nie ma promptu, bo to Thompson bez LLM: `mlagents/agents/improvement_agent.py`,
`mlagents/control/thompson.py`, `mlagents/control/base.py` (`STRATEGIES`, 9 akcji, l. 17–29). Gałąź z priorem od LLM
(`controller_prior == "llm"`, `improvement_agent.py`, l. 147–166) w E jest nieaktywna.

**Planista (plan zamrożony z M).**
- `mlagents/agent_utils/data_agent_utils.py`, `data_agent_prompt`;
- `mlagents/agent_utils/target_agent_utils.py`, `target_agent_prompt`;
- `mlagents/agent_utils/feature_agent_utils.py`, `no_focus_change_feature_agent_prompt` i
  `focus_change_feature_agent_prompt` (ta druga także w pętli, rola `feature_agent`).

**Wykonawca (generator kodu).** Węzeł: `mlagents/agents/code_generator_agent.py`, `code_generator_agent_node`
(l. 156 i dalej). Z historią rund (`run_history_for_prompt`, l. 30) wybiera szablon zależnie od zamówionej akcji.
Szablony są w `mlagents/agent_utils/code_generator_utils.py`:
- `create_no_change_focus_generator_prompt` (l. 39), dla iteracji 0;
- `create_algorithm_selection_prompt` (l. 351);
- `create_tuning_prompt` (l. 818) i `create_optuna_optimization_prompt` (l. 709), dla HYPERPARAMETERS;
- `create_feature_engineering_update_prompt` (l. 674) i `_data_action_instructions` (l. 588), dla akcji na danych;
- `create_decision_rule_prompt` (l. 508);
- `create_ensemble_prompt` (l. 546);
- `create_duplicate_warning` (l. 9) i `create_tried_on_leader_note` (l. 793);
- `_strategy_hints` (l. 503), czyli podpowiedzi z `HINTS`.

**Opisy akcji (`HINTS`).** `mlagents/control/strategy_contract.py`, `HINTS` (l. 326). Te same opisy dostali oceniający
V1: [G] `par_automation/V1/instrukcja.md`.

**Komunikaty odrzucenia ENF.** Warunek i powód: `mlagents/control/enf.py`, `enf_check`. Dozwolony skutek uboczny:
`ALLOWED_SIDE_EFFECTS = {"ALGORITHM_SELECTION": {"class_balancing"}}`. Powód ma jedną z dwóch postaci:
- `zamówiona akcja '{a}' NIE została wykonana; w kodzie zmieniło się: {D albo 'nic'}. Zrealizuj '{a}' i nie zmieniaj
  niczego innego.`
- `akcja '{a}' wykonana, ale zmieniono TAKŻE: {extra}. W tej rundzie wolno zmienić wyłącznie '{a}'; cofnij pozostałe
  zmiany do wersji lidera.`

Powód trafia do szablonu `contract_feedback` (`mlagents/control/strategy_contract.py`, l. 453–475). Szablon zaczyna się
od `STRATEGIA NIEZREALIZOWANA — kod trzeba wygenerować ponownie.`, a dalej zawiera:
- „Co jest nie tak:” z powodem;
- pełną treść sekcji kodu przypisanej akcji (`STRATEGY_SECTION`, l. 484);
- do 6 ostatnich odcisków wypróbowanych konfiguracji („NIE powtarzaj żadnej”);
- opcje realizacji z `HINTS`;
- zdanie końcowe „Reszta pipeline'u ma zostać bez zmian.”

Wywołanie jest w `mlagents/agents/code_execution_agent.py`, l. 243–290:
- najwyżej 2 odrzucenia na iterację (`max_contract_attempts`, domyślnie 2, l. 236);
- potem kod jest wykonywany mimo niezgodności;
- kodu z debuggera nie sprawdzamy (`source="debugger"`);
- decyzje trafiają do `enf_log.jsonl`.

Generator dostaje ten komunikat zamiast ostrzeżenia o duplikacie (`code_generator_agent.py`, l. 183–189).

**Komunikat o duplikacie** (oba ramiona): `code_execution_agent.py`, `duplicate_feedback` (l. 820), zaczyna się od
`DUPLICATE - NOT EXECUTED.`

**Naprawa (debugger).** `mlagents/agents/debugger_agent.py`, `debugger_agent_node` (l. 243):
- prompt główny `prompt = f"""…` (l. 306);
- krótszy prompt ponowienia `simple_prompt` (l. 355);
- instrukcje zależne od liczby prób i odcisku błędu: `get_strategy_instruction` (l. 127).

**Analiza błędu wykonania** (rola `code_execution_agent`): `code_execution_agent.py`, `analysis_prompt` (l. 351).

**Protokół ewaluacji.** Podmieniany w kodzie modelu przed wykonaniem: `mlagents/codegen/evaluation_template.py`,
`enforce_evaluation_protocol` (l. 419), wywołanie w `code_execution_agent.py`, l. 109–111.

### 5. Ziarna losowania

| Co | Gdzie | Reguła / wartość |
|---|---|---|
| Ziarno przebiegu (sterownik) | [ENF] `experiments/worldcist/cross_replay.py`, l. 407–409 | `controller_seed = 1 + int(sha256("plan|wyk|zbiór|rep|draw"), 16) % 400000`, klucz = `[slug(planista), slug(wykonawca), zbiór__s0, rep, draw]` (np. qwen / credit-approval / losowanie 0: 154628) |
| Thompson w iteracji | [ENF] `mlagents/agents/improvement_agent.py`, l. 139; `mlagents/control/base.py`, l. 49 | `np.random.RandomState(controller_seed * 10000 + iteracja)`; z niego losowania Beta, podłoga η i wybór akcji niewypróbowanej |
| Temperatura LLM | `cross_replay.py`, `TEMPERATURE = 0.7`, `MLAGENTS_ALL_TEMPERATURE` | 0,7 we wszystkich rolach; ponowienie po duplikacie też 0,7 (`RETRY_TEMPERATURE`, `mlagents/llm.py`, l. 210) |
| Ziarno generatora kodu | `mlagents/llm.py`, `sampling_seed`, l. 221–230; `generation_params`, l. 233 | `(controller_seed·1 000 003 + iteracja·7919 + replay_index·104 729 + retry) mod 2³¹`, `replay_index` = draw. Sprawdzone: 154628·1 000 003 = 9641228, tyle co pierwszy wpis w `events.jsonl` i iteracja 0 |
| Ziarno pozostałych ról (feature, debugger, analiza błędu) | `mlagents/llm.py`, `_all_roles_sampling`, l. 115–131; `cross_replay.py`, `set_context`, l. 91, 396 | `int(sha256(f"{base}|{rola}|{n}")[:8], 16) mod 2³¹`, gdzie `base = "code|" + klucz`, a n to kolejny numer wywołania roli w procesie. Sprawdzone: `feature_agent`, n = 1 → 439058891, jak w `events.jsonl` |
| Ziarno w Ollamie | `mlagents/llm.py`, l. 165–166 | ziarno idzie jako `seed` w zapytaniu OpenAI-compatible; zapisywane w `events.jsonl` (`seed`) i `compliance_log.jsonl` (`seed`, `temperature`) |
| Podział CV w pętli | `mlagents/codegen/evaluation_template.py`, l. 23–24, 100 | `StratifiedKFold(n_splits=10, shuffle=True, random_state=42)` (protokół `cv10` w stanie planu, `cross_replay.py`, l. 157) |
| Podział train / holdout | [ENF] `experiments/worldcist/prepare_data.py`, l. 28–32 | `StratifiedGroupKFold(5, shuffle=True, random_state=0)`, grupy = identyczny wektor cech; s0 = fold 0 |
| Kolejność ramion | `wc_enf.sh`, l. 12–20; wynik w [G] `results/par/enf/arm_order.json` | `random.Random(20261210)`, tasowanie `["on","off"]` w bloku (model, zbiór) |
| Analiza | [ENF] `experiments/par/analyze_par.py`, `SEED = 20261206`, `NPERM = 10 000` | permutacje i bootstrap; inne ziarna z protokołu: 20261207 (próbka V1), 20261208–20261209 (L), 20261211 (powtórka autora), 20261212 (moc), 20261213 (podzbiór H), zob. [G] `par_automation/protokol_v2.md` |

**Zastrzeżenie.** Ziarno nie daje pełnej determinizmu. Na GPU llama.cpp przy równoległych zapytaniach (dwa strumienie)
nie gwarantuje identycznych wyjść.

**Deklaracja powtarzalności: statystyczna (powtarzalność rozkładu), nie bitowa.** Ziarna są stałe i zapisane, ale
Ollama na GPU nie gwarantuje identycznych wyjść, a powtarzalności bitowej nie sprawdzaliśmy. Analizy (`analyze_par.py`)
są deterministyczne: polecenia dla E odtwarzają `stats_A.json` bit w bit.

### Wersje oprogramowania

- **Obraz pętli:** `python:3.13.13-slim-bookworm` ([ENF] `Dockerfile`). Obraz instaluje dokładnie `requirements.lock`
  (`--no-deps`, `pip check`, 122 pakiety, linux/amd64). Lokalne środowisko conda `mlagents` ma Python 3.13.13.
- **Kluczowe biblioteki** ([ENF] `requirements.lock`):

  | Grupa | Pakiety |
  |---|---|
  | uczenie maszynowe | scikit-learn 1.6.1, xgboost 3.1.3, lightgbm 4.6.0, catboost 1.2.10, imbalanced-learn 0.14.2, optuna 4.8.0 |
  | obliczenia i statystyka | numpy 2.1.3, pandas 2.3.3, scipy 1.16.3, statsmodels 0.14.6 |
  | klient LLM | langchain-core 1.6.3, langchain-openai 1.1.15, langgraph 1.1.8, openai 2.32.0 |

- Dane OpenML-CC18 są sprawdzane sumami SHA-256 przy budowie obrazu (`deploy/data_checksums.sha256`,
  `deploy/fetch_data.py`).

### Polecenia uruchomienia

**Budowa obrazu.** Obraz `mlagents:enf-eb5dcb9` zbudowano 2026-12-06 przez `docker compose` (usługa `runner`,
`GIT_COMMIT=enf-eb5dcb9`) z kodu ENF w commicie `eb5dcb9`. Na VM 172.16.15.29 (odczyt 13.12.2026) obraz ma ID
`402bcd1f102e`, a obraz bazowy to `python:3.13.13-slim-bookworm@sha256:355bfa66…`.

**Eksperyment E** (Ollama przez tunel; plik `deploy/server.env` utworzony z `deploy/ollama-tunnel.env.example`):
```bash
IMG=enf-eb5dcb9 nohup bash ~/wc_enf.sh > ~/wc_enf.log 2>&1 &
```
Skrypt `wc_enf.sh` dla każdego klucza wywołuje:
```bash
docker compose -p mlagents -f docker-compose.yml -f deploy/compose.remote-llm.yml --env-file deploy/server.env \
  run --rm --no-deps -T -e LANGCHAIN_TRACING_V2=false -e LANGSMITH_TRACING=false runner \
  python -u -m experiments.worldcist.cross_replay code --model "$M" --suite /app/results/worldcist/suite \
  --out /app/results/par/enf/$ARM --reps 1 --draws 6 --iterations 8 --planners "$M" --datasets ${D}__s0 [--enforce-ast]
```
Kolejność: najpierw Qwen3.8, potem North. Każdy model idzie w dwóch strumieniach po trzy zbiory. Ramię `on` dostaje
flagę `--enforce-ast` (stan: `enforce_contract=True`, `contract_detector="ast"`, `cross_replay.py`, l. 417).

Wspólne parametry E ([G] `par_automation/protokol_v2.md` §2; `cross_replay.py`, l. 33–39):
- 8 iteracji (rundy 0–7);
- `MAX_DEBUG = 3`;
- limit wykonania kodu 300 s;
- przerwanie po 3 kolejnych przekroczeniach czasu (`MAX_TIMEOUTS`).

**Analiza.** Polecenia złożone z `argparse` w `analyze_par.py` (l. 749–770) i ze ścieżek w `inputs_sha256.json`.
Dokładne wywołania nie są nigdzie zapisane.

**Sprawdzone 12.12.2026 dla E:** te dwa wywołania odtwarzają `E/rounds.jsonl` i `E/runs.jsonl` bit w bit, a
`stats_A.json` z dokładnością do 1e-15. Uruchomione lokalnie na kopii danych o tych samych skrótach SHA-256.
```bash
python -m experiments.par.analyze_par extract --source on:results/par/enf/on off:results/par/enf/off --out results/par/analysis/E
python -m experiments.par.analyze_par stats --dir results/par/analysis/E --family A --e6-ref results/par/analysis/R \
    --json results/par/analysis/E/stats_A.json
```

Pozostałe analizy (M, R, R0, A3, `extra`) uruchamia się tak samo, zmieniając `--source` i rodzinę testów; źródła
danych są zapisane w `inputs_sha256.json` każdego katalogu (R: `results/worldcist/repeat_par`, R0 i M:
`results/worldcist/main_merged`).
Pozostałe skrypty mają wywołania zapisane w docstringach:
- holdout: [ENF] `experiments/worldcist/holdout_eval.py`;
- arkusze V1: `experiments/par/make_v1.py`, l. 14–16;
- E1 (ii): `experiments/par/e1_validity.py`, l. 16–17;
- moc P2–P4: `experiments/par/power_p234.py`, l. 11;
- kontrola wycieku L: `experiments/par/leak_control.py`, l. 15–16;
- ocena ślepa detektorów: [G] `par_automation/README.md` (`experiments.detector.evaluate_blind`).

Skróty SHA-256 wejść analizy: [G] `results/par/analysis/{E,M,R,R0}/inputs_sha256.json`.

---

## B. Specyfikacja detektora AST

**Wersja zamrożona.** [G] `mlagents/control/action_detector.py` z commitu `c909599` (1.12.2026), SHA-256
`d683644272b46cfc543a6da353c0b805489776111b757db964bd30ee919009fd`. Ten sam plik jest w `eb5dcb9`, w HEAD
`par-enf` i w [G] (sprawdzone `sha256sum`).

Testy:
- [G] `tests/test_action_detector.py`, 22 testy;
- [ENF] `tests/test_enf.py`, 15 testów.

Zgodność D w pętli z D offline sprawdza [ENF] `experiments/par/check_enf_offline.py` (50/50 rund M).

**Zasada działania.**
1. `profile(code)` parsuje skrypt (`ast.parse`) i zbiera **wywołania** (tworzone obiekty). Importy się nie liczą.
2. Każde wywołanie dostaje kategorię według nazwy klasy i rolę według tego, w czym siedzi, także przez zmienne
   przypisane na poziomie skryptu.
3. `detect_actions(lider, nowy)` porównuje zbiory klas i podpisów w polach profilu i zwraca zbiór akcji D albo `None`,
   gdy któregoś kodu nie da się sparsować.

Oba kody porównujemy po podmianie protokołu ewaluacji ([G] `par_automation/protokol_v2.md` §3.1).

### 6. Klasa komponentu → rola → akcja

**Kategorie** (stałe na początku pliku, `_category`):

| Kategoria | Klasy / wywołania |
|---|---|
| scaler | `StandardScaler`, `MinMaxScaler`, `RobustScaler`, `MaxAbsScaler`, `Normalizer`, `PowerTransformer`, `QuantileTransformer` |
| encoder | `OneHotEncoder`, `OrdinalEncoder`, `TargetEncoder`, `BinaryEncoder`, `CountEncoder`, `HashingEncoder`, `LeaveOneOutEncoder`, `WOEEncoder`, `CatBoostEncoder`, `get_dummies` |
| sampler | `SMOTE`, `SMOTENC`, `SMOTEN`, `ADASYN`, `BorderlineSMOTE`, `SVMSMOTE`, `KMeansSMOTE`, `RandomOverSampler`, `RandomUnderSampler`, `NearMiss`, `TomekLinks`, `SMOTETomek`, `SMOTEENN`, `EditedNearestNeighbours`, `compute_sample_weight`, `compute_class_weight` |
| selector | `SelectKBest`, `SelectPercentile`, `RFE`, `RFECV`, `VarianceThreshold`, `SelectFromModel`, `SequentialFeatureSelector`, `PCA`, `TruncatedSVD`, `GenericUnivariateSelect`, `SelectFpr`, `SelectFdr`, `SelectFwe`, `BorutaPy` |
| tuner | `GridSearchCV`, `RandomizedSearchCV`, `HalvingGridSearchCV`, `HalvingRandomSearchCV`, `BayesSearchCV`, `create_study`; także słowo `optuna` w kodzie i słowniki przestrzeni parametrów (zmienna z `param`/`grid`/`space` w nazwie albo klucze `krok__param`) |
| ensemble | `VotingClassifier`, `StackingClassifier`, `BaggingClassifier` |
| decision | `CalibratedClassifierCV`, `TunedThresholdClassifierCV`, `FixedThresholdClassifier` |
| model | każda klasa kończąca się na `Classifier` (`RandomForestClassifier`, `XGBClassifier`, `LGBMClassifier`, `CatBoostClassifier`, `HistGradientBoostingClassifier`…) oraz `SVC`, `NuSVC`, `LinearSVC`, `LogisticRegression(CV)`, NB (5 wariantów), `LinearDiscriminantAnalysis`, `QuadraticDiscriminantAnalysis`, `RidgeClassifier`, `Perceptron` |
| transparent (przepuszcza rolę do środka, sam nie jest składnikiem) | `Pipeline`, `make_pipeline`, `ImbPipeline`, `ColumnTransformer`, `make_column_transformer`, `FeatureUnion`, `OneVsRestClassifier`, `OneVsOneClassifier`, `MultiOutputClassifier`, `TransformedTargetRegressor` |
| własne klasy (`_custom_kind`) | klasa z bazą `BaseEstimator`/`ClassifierMixin`/`TransformerMixin` albo z metodami fit+transform lub fit+predict. Rodzaj ustalany po nazwie (Encod / Scal / Select / Sampl\|SMOTE), po parametrach `__init__` (`estimators`, `models`… → ensemble), po `TransformerMixin` (transformer) albo po treści (`predict_proba` z progiem, argmax lub wagami → decision); w pozostałych przypadkach model. Podpis obejmuje skrót MD5 znormalizowanego źródła klasy |

**Role** (funkcja `mark`):
- `in_selector`: model wewnątrz selektora (np. `SelectFromModel(ExtraTrees…)`);
- `in_sampler`: model wewnątrz samplera;
- `member`: model wewnątrz zespołu;
- `final`: pozostałe przypadki.

Kalibracja (`decision`) przekazuje rodzicowi rolę `final`.

**Pole profilu → akcja** (`detect_actions`):

| Zmiana między liderem a nowym kodem | Akcja |
|---|---|
| klasy lub podpisy scalerów | `scaling_method` |
| klasy lub podpisy enkoderów | `encoding_method` |
| klasy lub podpisy samplerów; model w roli `in_sampler`; argumenty balansowania (`class_weight`, `scale_pos_weight`, `auto_class_weights`, `is_unbalance`, `class_weights`, `sample_weight`) w modelu, zespole, kalibracji lub tunerze | `class_balancing` |
| klasy lub podpisy selektorów; model w roli `in_selector`; kolumny w `drop(columns=…)`, `drop([...], axis=1)`, `del` | `feature_selection` |
| `X['nowa'] = wyrażenie`, `X.assign(...)` (derived); `X['k'] = f(X['k'])` (col_transform); własne transformatory | `derived_features` |
| klasy lub podpisy `decision` | `decision_rule` |
| pojawienie się lub zniknięcie zespołu; przy zespole w obu kodach zmiana klasy lub podpisu opakowania albo zmiana zbioru klas członków | `ensemble` |
| brak zespołu w obu kodach i zmiana zbioru klas modelu końcowego | `ALGORITHM_SELECTION` |
| ten sam zbiór klas modelu i członków, a zmienione argumenty modelu (bez balansowania) lub członków, klasa tunera albo przestrzeń parametrów | `HYPERPARAMETERS` |

Dopuszczenie w ENF i w kategorii „czysto (wąsko)”: przy `ALGORITHM_SELECTION` wolno zmienić `class_balancing`
([ENF] `mlagents/control/enf.py`, `ALLOWED_SIDE_EFFECTS`; [G] `par_automation/protokol_v2.md` §3.1).

### 7. Normalizacja argumentów i co detektor pomija

Źródło: `_norm`, `_kw_sig`, `IGNORED_KWARGS`, `BALANCING_KWARGS`, `profile`.
- **Tekst węzła przez `ast.unparse`.** Komentarze, formatowanie, białe znaki i cudzysłowy nie wpływają na porównanie.
- **Pomijane argumenty nazwane:** `random_state`, `n_jobs`, `verbose`, `verbosity`, `silent`, `thread_count`, `seed`,
  `random_seed`, `logging_level`, `allow_writing_files`, `use_label_encoder`, `nthread`.
- **Argumenty balansowania** usuwane z podpisu modelu końcowego (`model_params`) i liczone osobno jako `class_balancing`.
- **Pomijane w podpisie argumenty, których wartość jest wywołaniem, listą albo nazwą zmiennej**, np. estymator w
  środku, lista kolumn `['a','b']`, `cv=skf`. Pozycyjne pomijane, gdy są wywołaniem lub nazwą. Zagnieżdżone estymatory
  liczą się osobno, bo mają własne węzły wywołań. **Listy kolumn są więc niewidoczne.**
- **Pozostałe argumenty sortowane**, kolejność `k=v` nie ma znaczenia.
- **Porównanie zbiorów, nie krotności ani przepływu danych.** Ta sama klasa z tym samym podpisem w dwóch miejscach to
  jeden element. Usunięcie jednego wystąpienia albo utworzenie obiektu, który potem nie jest używany, nie zmienia
  profilu.
- **Wywołania wewnątrz własnych klas** nie liczą się osobno. Ich treść wchodzi do skrótu źródła klasy.
- **Niewidoczne kategorie.** Imputery (`SimpleImputer`, `KNNImputer`) i `LabelEncoder` nie należą do żadnej kategorii,
  więc ich zmiany detektor pomija. Tak samo zmiany kodu poza wywołaniami: pętle przetwarzania, `replace`, warunki.
- **Kod nieparsowalny** (`SyntaxError`) daje `None`. Runda jest wtedy poza mianownikiem, a ENF nic nie odrzuca.

### 8. Przykłady błędów detektora

Identyfikatory `R…` pochodzą z [G] `par_automation/V1/V1_klucz.json`, gdzie jest klucz przebiegu, iteracja (`it`) i
rewizja. Oceny:
- autor na H: `V1_H_oceny.json`;
- agent: `V1_oceny_agent.jsonl`;
- diffy: `V1_pozycje.json`.

Wybrane są rundy, w których **autor i agent zgodnie** ocenili inaczej niż detektor. Na H jest 9 takich rund dla
„czysto (wąsko)” i 3 dla „wykonana”.

**Fałszywie czyste** (detektor: D = {a}, ludzie: nieczyste):
1. **R9362.** E, kontrola, qwen3.8 / eucalyptus / losowanie 1, it 7, zamówione `class_balancing`, D = {class_balancing}.
   W potoku dodano `RandomUnderSampler`, ale usunięto z niego `SimpleImputer` i `StandardScaler`. `StandardScaler()`
   jest nadal tworzony w innym miejscu skryptu, więc zbiór podpisów się nie zmienia, a imputerów detektor nie śledzi.
2. **R6150.** E, kontrola, north / credit-approval / losowanie 3, it 5, zamówione `ALGORITHM_SELECTION`,
   D = {ALGORITHM_SELECTION, class_balancing}. RF zamieniony na `CatBoostClassifier`, a cały `ImbPipeline` z
   preprocesorem i samplerem przestał być używany. `ColumnTransformer` ze skalerem i enkoderami jest nadal
   zdefiniowany, więc detektor nie widzi zmiany: liczy utworzone obiekty, a nie przepływ danych. Podobny przypadek to
   R4530 (north / splice).

**Fałszywie niewykonane / niezgodne** (detektor: a ∉ D albo nieczyste, ludzie: wykonana i czysta):

3. **R8463.** E, kontrola, qwen3.8 / eucalyptus / losowanie 3, it 3, zamówione `encoding_method`, D = ∅. Część kolumn
   kategorycznych dostała `LabelEncoder` zamiast `OneHotEncoder`. `LabelEncoder` nie należy do `ENCODERS`.
4. **R1569.** E, kontrola, qwen3.8 / splice / losowanie 2, it 6, zamówione `encoding_method`, D = ∅. Binarne cechy
   pochodne wyjęto z listy kolumn `OneHotEncoder` i dodano jako `passthrough`. Zmiana dotyczy tylko list kolumn, a
   listy nie wchodzą do podpisu.
5. **R1076.** E, ENF, north / qsar-biodeg / losowanie 5, it 4, zamówione `ALGORITHM_SELECTION`,
   D = {ALGORITHM_SELECTION, scaling_method}. LogisticRegression zastąpiona RandomForest, a skaler, zbędny dla drzew,
   usunięty. Detektor poprawnie widzi zmianę skalera. Rozbieżność wynika z definicji: A(a) dopuszcza tylko balansowanie,
   a oceniający uznali usunięcie skalera za część zmiany algorytmu. Podobne przypadki: R7911 (autor: czysto, agent:
   nie), R4810 i R1790 (agent: czysto).
6. **R8326** (niejednoznaczność `HINTS`). E, ENF, qwen3.8 / eucalyptus / losowanie 4, it 7, zamówione `ensemble`,
   D = {ensemble, scaling_method}. LogReg zastąpiony soft `VotingClassifier` (GB + ET + LR). Według obu oceniających
   efektywny preprocesor jest bez zmian. Agent zaznaczył jako wykonane i `ensemble`, i `ALGORITHM_SELECTION`, bo
   `HINTS` dla ALGORITHM_SELECTION zawiera „model zespołowy zamiast pojedynczego”.

   Detektor rozstrzyga to sztywno:
   - pojawienie się lub zniknięcie zespołu to zawsze `ensemble`, a nigdy `ALGORITHM_SELECTION`;
   - dlatego zamiana zespołu na pojedynczy model przy zamówionym ALGORITHM_SELECTION daje „niewykonana”. Przykłady:
     R4193, R5173, R8496. Agent ocenił tam „wykonana”, autor ocenił tylko R8496 (wykonana: nie).

   §13 protokołu (wpis 11.12, „Niejednoznaczność HINTS”, sprostowany wpisem z 13.12) dotyczy 3 rund: **R1025, R8326,
   R9842**. Agent ocenił je jako czyste i podał akcje {ensemble, ALGORITHM_SELECTION}. Z ocen autora na H dotyczy to
   tylko R8326 (autor: czysta, detektor: nieczysta); R9842 detektor uznaje za czystą, a R1025 to runda M poza H.
   R1076 (detektor widzi skalowanie, ludzie nie) to inny rodzaj rozbieżności.
