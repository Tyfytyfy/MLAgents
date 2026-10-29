#!/usr/bin/env bash
# Odtwarza requirements.lock z requirements.txt w czystym obrazie Pythona.
# Wersje posrednie sa zawezone do deploy/constraints-conda-mlagents.txt, czyli do srodowiska,
# na ktorym liczono przebiegi referencyjne. Uruchamiac tylko przy swiadomej zmianie zaleznosci:
# nowy lock to nowe srodowisko wykonawcy, a wiec potencjalnie inne zmierzone epsilon.
set -euo pipefail
cd "$(dirname "$0")/.."
OBRAZ="${PYTHON_IMAGE:-python:3.13.13-slim-bookworm}"
TMP="$(mktemp)"
docker run --rm -i -v "$PWD/requirements.txt:/r/requirements.txt:ro" "$OBRAZ" bash -c \
  "cat > /tmp/c.txt; pip install -q --disable-pip-version-check --root-user-action=ignore \
   -r /r/requirements.txt -c /tmp/c.txt >&2 && pip check >&2 && pip freeze --all" \
  < deploy/constraints-conda-mlagents.txt > "$TMP"
{
  echo "# Zamrozone domkniecie requirements.txt dla ${OBRAZ}, linux/amd64."
  echo "# Wersje posrednie zawezone do srodowiska conda 'mlagents', na ktorym liczono przebiegi"
  echo "# referencyjne (122 pakiety, zgodne co do wersji). Odtworzenie: deploy/lock_requirements.sh"
  grep "==" "$TMP" | grep -v "^pip=="
} > requirements.lock
rm -f "$TMP"
echo "zapisano requirements.lock ($(grep -c '==' requirements.lock) pakietow)"
