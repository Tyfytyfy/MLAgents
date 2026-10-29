# Wdrożenie na serwerze GPU

Od czystego serwera do pierwszego przebiegu. Program badań, czyli co i ile uruchamiać, jest
w [docs/czytaj/15_program_eksperymentow.md](../docs/czytaj/15_program_eksperymentow.md).

## Co jest w środku

| element | rola |
|---|---|
| `Dockerfile` | obraz pętli: Python 3.13.13, dokładnie `requirements.lock`, użytkownik bez uprawnień, dane programu ze sprawdzonymi sumami |
| `docker-compose.yml` | `vllm` (model na GPU) i `runner` (pętla) w sieci wewnętrznej bez internetu |
| `deploy/server.env.example` | model, tryb rozumowania, wersja vLLM, zasoby |
| `deploy/smoke_test.sh` | sprawdzenie w minutę, czy wszystko działa |
| `deploy/fetch_data.py` | pobiera 8 zbiorów programu i sprawdza SHA-256 |
| `deploy/llm_check.py` | N wywołań modelu przy każdej temperaturze (zadanie 0.7) |
| `deploy/serve_model.sh` | vLLM bez compose, gdyby compose był niedostępny |
| `deploy/lock_requirements.sh` | odtwarza `requirements.lock`, tylko przy świadomej zmianie zależności |

## Dlaczego środowisko jest zamrożone

Kod generowany przez model importuje sklearn, imblearn, optuna, xgboost, lightgbm i catboost.
Inna wersja albo brak biblioteki zmienia to, ile kodu się wykonuje, a więc zmierzone ε.
Środowisko jest częścią układu, który certyfikujemy w badaniu Z3, a nie szczegółem instalacji.

`requirements.lock` ma 122 pakiety, zgodne co do wersji ze środowiskiem conda `mlagents`, na
którym liczono przebiegi z GPT. Sprawdzone: pięć pipeline'ów testu dymnego daje w obrazie
dokładności identyczne z lokalnymi, co do czwartego miejsca.

## Bezpieczeństwo i koszty

- **Kod z modelu nie ma internetu.** Sieć `sandbox` jest wewnętrzna: runner widzi tylko
  serwer modelu. Sprawdzone: PyPI i api.openai.com są niedostępne, `vllm:8000` dostępny.
- **Nie doinstaluje pakietów.** Działa jako `uid=1000` bez zapisu do `site-packages`.
- **Nie zawoła płatnego API.** `MLAGENTS_LOCAL_ONLY=1` sprawia, że `get_llm` rzuca błąd przy
  każdej roli kierowanej poza model lokalny, także przy nadpisaniu jednej roli
  (`LLM_MODEL_<ROLA>=openai:...`). Sprawdzone w kontenerze.
- **Kluczy nie ma w obrazie.** `.env` i `deploy/server.env` są w `.dockerignore`.

## Kroki

```bash
# 0. Na serwerze: Docker z obsługą GPU (nvidia-container-toolkit)
docker run --rm --gpus all nvidia/cuda:12.8.0-base-ubuntu24.04 nvidia-smi

# 1. Kod i konfiguracja
git clone <repo> MLAgents && cd MLAgents
cp deploy/server.env.example deploy/server.env     # MODEL, SERVED_NAME, LOCAL_REASONING_EFFORT
export GIT_COMMIT=$(git rev-parse --short HEAD)

# 2. Obraz: pobiera brakujące dane i sprawdza ich sumy; błąd sumy przerywa budowę
docker compose --env-file deploy/server.env build runner

# 3. Model: pierwszy start pobiera wagi (sieć `internet`), potem healthcheck
docker compose --env-file deploy/server.env up -d vllm
docker compose --env-file deploy/server.env logs -f vllm      # do "Application startup complete"

# 4. Test dymny razem z modelem (kryterium zadania 0.7: 100 wywołań przy obu temperaturach)
docker compose --env-file deploy/server.env run --rm -e SMOKE_LLM_N=100 \
    runner bash deploy/smoke_test.sh --with-llm

# 5. Pierwszy krótki przebieg, przed lejkiem Z1
docker compose --env-file deploy/server.env run --rm runner \
    python -m experiments.run_controller_study --arms thompson --datasets vehicle \
    --seeds 0 --max-iterations 3 --mask feasibility_only --bernoulli
```

Zmiana modelu: nowe `MODEL` i `SERVED_NAME` w `deploy/server.env`, potem
`docker compose --env-file deploy/server.env up -d vllm`.

## Flagi badań zbieżności

| flaga | zadanie | znaczenie |
|---|---|---|
| `--mask feasibility_only` | 0.3 | maska bez reguł wyczerpania i niewykonalności, które łamały (Z1) |
| `--bernoulli` | 0.4 | aktualizacje Thompsona jako próby 0/1, jak u Agrawala–Goyala |
| `--generator-temperature 0.7` | 0.7, K1a | temperatura generatora kodu, domyślnie 0,0 |
| `--eta 0.1` | Z4 | podłoga eksploracji |

Każda generacja zostawia wiersz w `compliance_log.jsonl` obok plików kodu (zadanie 0.1):
zamówiona akcja, akcje wykonane wobec lidera, zgodność, „nic się nie zmieniło”, plik
identyczny z poprzednim, duplikat, temperatura, tryb maski.

## Test wdrożenia bez GPU

Nakładka `deploy/compose.fake-llm.yml` podmienia vLLM na atrapę zgodną z OpenAI. Atrapa
zapisuje, co pętla wysłała. Przechodzi cały compose: sieć, bezpiecznik, temperaturę,
`reasoning_effort`.

```bash
docker build -t mlagents:test .
export GIT_COMMIT=test
C="docker compose -f docker-compose.yml -f deploy/compose.fake-llm.yml --env-file deploy/server.env.example"
$C up -d vllm && $C run --rm runner bash deploy/smoke_test.sh --with-llm; $C down
```

## Czego to jeszcze nie sprawdza

- **Prawdziwego modelu na GPU.** Atrapa odpowiada stałym tekstem, więc pełna iteracja pętli
  (generacja, wykonanie, nagroda) przejdzie dopiero przy prawdziwym modelu, w kroku 5.
- **Wersji vLLM wobec nowych modeli.** `v0.32.0` to najnowsze wydanie stabilne z 18.10.2026.
  Jeśli model wymaga nowszego, zmień `VLLM_IMAGE` i zapisz to w manifeście.
- **Kolejki, wznawiania i manifestu przebiegu.** To zadanie 0.6, jeszcze niezrobione.
- **Apptainera/Singularity.** Gdyby serwer nie pozwalał na Dockera:
  `apptainer build mlagents.sif docker-daemon://mlagents:<GIT_COMMIT>`. Sieć wewnętrzną
  trzeba wtedy odtworzyć inaczej.
