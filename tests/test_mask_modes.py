"""Zadanie 0.3: tryb maski akcji (docs/czytaj/15 Z0, dok. 14 §10 pkt 6).

(Z1) wymaga, zeby maska nie blokowala akcji poprawiajacej. Reguly wyuczone z dziennika
(wyczerpanie, niewykonalnosc) to lamaly; regula deklaratywna (wlasnosc zbioru i modelu)
blokuje tylko akcje, ktore z definicji nic nie zmienia.
"""

import pytest

from mlagents.control.base import STRATEGIES
from mlagents.control.strategy_contract import MASK_MODES, available_strategies

# 5 roznych skalerow -> 'scaling_method' wyczerpane (prog 5)
WYCZERPANY = [{"fingerprint": f"skaler:{s}|model:svc", "strategy": "scaling_method", "accuracy": 0.8}
              for s in ("std", "minmax", "robust", "maxabs", "quantile")]
# 3 wykonane proby 'class_balancing' bez zadnego samplera -> 'niewykonalna'
NIEWYKONALNY = [{"fingerprint": "model:svc", "strategy": "class_balancing", "accuracy": 0.8}
                for _ in range(3)]
# zero kolumn tekstowych -> 'encoding_method' zablokowane deklaratywnie
META = {"imbalance_ratio": 0.3, "log_n_features": 1.0}


def podziel(mask, log):
    return available_strategies(STRATEGIES, META, "", kolumny_tekstowe=0,
                                trial_log=log, mask=mask)


def test_tryby():
    assert MASK_MODES == ("full", "feasibility_only", "off")


def test_full_bez_zmian_blokuje_wszystkie_trzy_rodzaje():
    dozwolone, blokady = podziel("full", WYCZERPANY + NIEWYKONALNY)
    assert "wyczerpane" in blokady["scaling_method"]
    assert "niewykonalna" in blokady["class_balancing"]
    assert "encoding_method" in blokady
    assert not {"scaling_method", "class_balancing", "encoding_method"} & set(dozwolone)


def test_domyslny_tryb_to_full():
    domyslny = available_strategies(STRATEGIES, META, "", 0, trial_log=WYCZERPANY + NIEWYKONALNY)
    assert domyslny == podziel("full", WYCZERPANY + NIEWYKONALNY)


def test_feasibility_only_wylacza_reguly_z_dziennika():
    dozwolone, blokady = podziel("feasibility_only", WYCZERPANY + NIEWYKONALNY)
    assert "scaling_method" in dozwolone
    assert "class_balancing" in dozwolone
    # regula deklaratywna zostaje
    assert "encoding_method" in blokady
    assert all("wyczerpane" not in p and "niewykonalna" not in p for p in blokady.values())


def test_off_dopuszcza_wszystko():
    dozwolone, blokady = podziel("off", WYCZERPANY + NIEWYKONALNY)
    assert dozwolone == list(STRATEGIES)
    assert blokady == {}


def test_nieznany_tryb_to_blad():
    with pytest.raises(ValueError):
        podziel("czesciowo", [])


def test_runner_przekazuje_tryb_do_stanu(tmp_path):
    from experiments.run_controller_study import build_state
    (tmp_path / "d.csv").write_text("a,y\n1,0\n2,1\n", encoding="utf-8")
    cfg = {"_dataset_path": tmp_path / "d.csv", "dataset_name": "d", "objective": "x"}
    assert build_state(cfg, {}, "thompson", 0, None, tmp_path, 5)["mask_mode"] == "full"
    st = build_state(cfg, {}, "thompson", 0, None, tmp_path, 5, mask_mode="feasibility_only")
    assert st["mask_mode"] == "feasibility_only"
