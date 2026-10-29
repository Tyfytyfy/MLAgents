# Obraz petli MLAgents do badan na serwerze (docs/czytaj/15_program_eksperymentow.md, Z0).
#
# Srodowisko jest czescia badanego ukladu: kod generowany przez model importuje sklearn,
# imblearn, optuna, xgboost, lightgbm i catboost, wiec ich wersje wplywaja na to, ile kodu
# sie wykonuje, czyli na zmierzone epsilon. Dlatego obraz instaluje dokladnie
# requirements.lock (--no-deps) i sprawdza spojnosc przez pip check.
#
# Kod generowany uruchamia sie w tym kontenerze jako uzytkownik bez uprawnien, ktory nie
# moze doinstalowac pakietow. Siec ogranicza docker-compose.yml.

FROM python:3.13.13-slim-bookworm

# libgomp1: OpenMP dla lightgbm, xgboost i catboost (w obrazie slim go nie ma)
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg

WORKDIR /app
COPY requirements.lock .
RUN pip install --root-user-action=ignore --no-deps -r requirements.lock && pip check

RUN useradd --create-home --uid 1000 badacz
COPY --chown=badacz:badacz . .

# Dane programu: brakujace CSV pobierane z OpenML; obraz nie zbuduje sie, gdy suma SHA-256
# ktoregokolwiek zbioru rozni sie od deploy/data_checksums.sha256.
USER badacz
RUN python deploy/fetch_data.py

# Wersja kodu do manifestu przebiegu: docker build --build-arg GIT_COMMIT=$(git rev-parse HEAD)
ARG GIT_COMMIT=unknown
ENV MLAGENTS_GIT_COMMIT=${GIT_COMMIT}

CMD ["bash", "deploy/smoke_test.sh"]
