"""Pobiera zbiory programu badan z OpenML i sprawdza ich sumy kontrolne.

Pliki CSV nie sa w repozytorium (.gitignore), a konfiguracje sa - i bywaja poprawiane
recznie (cel, opis), wiec ten skrypt NIGDY nie pisze config.yaml. Inaczej niz
experiments/dataset_tools/fetch_openml_suite, ktory przy braku CSV generuje oba pliki
od nowa i pobiera caly zestaw (72 zbiory).

Zbior jest przyjmowany tylko wtedy, gdy SHA-256 zgadza sie z deploy/data_checksums.sha256,
czyli z plikami, na ktorych liczono dotychczasowe przebiegi. Zmiana danych po stronie
OpenML konczy sie bledem, a nie cichym przebiegiem na innych danych.

Uzycie:
    python deploy/fetch_data.py            # pobierz brakujace, sprawdz wszystkie
    python deploy/fetch_data.py --check    # tylko sprawdz, bez sieci
"""

import argparse
import hashlib
import os
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
LISTA = ROOT / "deploy" / "datasets.txt"
SUMY = ROOT / "deploy" / "data_checksums.sha256"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blok in iter(lambda: f.read(1 << 20), b""):
            h.update(blok)
    return h.hexdigest()


def wczytaj_sumy(path: Path = SUMY) -> dict[str, str]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            suma, sciezka = line.split(maxsplit=1)
            out[sciezka.strip()] = suma
    return out


def zbiory(path: Path = LISTA) -> list[str]:
    return [l.strip() for l in path.read_text(encoding="utf-8").splitlines()
            if l.strip() and not l.startswith("#")]


def csv_zbioru(root: Path, zbior: str) -> tuple[Path, int]:
    cfg = yaml.safe_load((root / "data" / "suites" / zbior / "config.yaml").read_text(encoding="utf-8"))
    return root / "data" / "suites" / zbior / cfg["dataset_path"], int(cfg["source"]["dataset_id"])


def pobierz(did: int, cel: Path) -> None:
    import openml
    ds = openml.datasets.get_dataset(did, download_data=True, download_qualities=False,
                                     download_features_meta_data=False)
    df, _, _, _ = ds.get_data(dataset_format="dataframe")
    tmp = cel.with_suffix(".csv.part")
    df.to_csv(tmp, index=False)        # tak samo jak fetch_openml_suite.fetch_one
    os.replace(tmp, cel)


def main(argv=None, root: Path = ROOT) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="tylko sprawdz sumy, bez pobierania")
    args = ap.parse_args(argv)

    sumy = wczytaj_sumy(root / "deploy" / "data_checksums.sha256")
    bledy = 0
    for zbior in zbiory(root / "deploy" / "datasets.txt"):
        csv, did = csv_zbioru(root, zbior)
        klucz = str(csv.relative_to(root))
        if klucz not in sumy:
            print(f"BLAD   {zbior}: brak sumy kontrolnej dla {klucz}")
            bledy += 1
            continue
        if not csv.exists():
            if args.check:
                print(f"BRAK   {zbior}")
                bledy += 1
                continue
            print(f"POBIERAM {zbior} (OpenML {did})", flush=True)
            pobierz(did, csv)
        if sha256(csv) != sumy[klucz]:
            print(f"BLAD   {zbior}: suma SHA-256 inna niz w {SUMY.name} - "
                  f"to nie sa dane, na ktorych liczono dotychczasowe przebiegi")
            bledy += 1
        else:
            print(f"OK     {zbior}")
    print("wszystkie zbiory zgodne" if not bledy else f"{bledy} problem(ow)")
    return 1 if bledy else 0


if __name__ == "__main__":
    sys.exit(main())
