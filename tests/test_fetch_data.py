"""Zadanie 0.8: deploy/fetch_data.py - dane tylko z zgodna suma kontrolna, config.yaml nietkniety."""

import hashlib
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("fetch_data", ROOT / "deploy" / "fetch_data.py")
fd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fd)

TRESC = "a,y\n1,0\n2,1\n"
CONFIG = "dataset_path: d.csv\nsource:\n  dataset_id: 7\n"


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "deploy").mkdir()
    z = tmp_path / "data" / "suites" / "cc18" / "d"
    z.mkdir(parents=True)
    (z / "config.yaml").write_text(CONFIG, encoding="utf-8")
    (z / "d.csv").write_text(TRESC, encoding="utf-8")
    (tmp_path / "deploy" / "datasets.txt").write_text("# komentarz\ncc18/d\n", encoding="utf-8")
    suma = hashlib.sha256(TRESC.encode()).hexdigest()
    (tmp_path / "deploy" / "data_checksums.sha256").write_text(
        f"{suma}  data/suites/cc18/d/d.csv\n", encoding="utf-8")
    return tmp_path


def test_zgodny_plik(repo):
    assert fd.main(["--check"], root=repo) == 0


def test_zmieniony_plik_to_blad(repo):
    (repo / "data/suites/cc18/d/d.csv").write_text(TRESC + "3,0\n", encoding="utf-8")
    assert fd.main(["--check"], root=repo) == 1


def test_brak_pliku_przy_check_to_blad_bez_sieci(repo, monkeypatch):
    (repo / "data/suites/cc18/d/d.csv").unlink()
    monkeypatch.setattr(fd, "pobierz", lambda *a: pytest.fail("--check nie moze pobierac"))
    assert fd.main(["--check"], root=repo) == 1


def test_pobranie_brakujacego_i_config_nietkniety(repo, monkeypatch):
    csv = repo / "data/suites/cc18/d/d.csv"
    csv.unlink()
    wolania = []

    def falszywe_pobierz(did, cel):
        wolania.append(did)
        cel.write_text(TRESC, encoding="utf-8")

    monkeypatch.setattr(fd, "pobierz", falszywe_pobierz)
    assert fd.main([], root=repo) == 0
    assert wolania == [7]
    assert (repo / "data/suites/cc18/d/config.yaml").read_text(encoding="utf-8") == CONFIG


def test_pobrane_inne_dane_to_blad(repo, monkeypatch):
    (repo / "data/suites/cc18/d/d.csv").unlink()
    monkeypatch.setattr(fd, "pobierz", lambda did, cel: cel.write_text("inne\n", encoding="utf-8"))
    assert fd.main([], root=repo) == 1


def test_lista_programu_ma_sumy_dla_wszystkich_zbiorow():
    sumy = fd.wczytaj_sumy()
    lista = fd.zbiory()
    assert len(lista) == 8
    for zbior in lista:
        csv, did = fd.csv_zbioru(ROOT, zbior)
        assert str(csv.relative_to(ROOT)) in sumy
        assert did > 0
