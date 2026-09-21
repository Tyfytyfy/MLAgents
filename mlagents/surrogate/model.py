"""Model zastępczy: las losowy nad zbadanymi specyfikacjami (w duchu SMAC).

Zamiast uczyć się, która z sześciu STRATEGII jest dobra, las uczy się, który punkt
PRZESTRZENI SPECYFIKACJI daje jaki wynik — i modeluje interakcje między polami,
bo drzewa dzielą przestrzeń warunkowo.

Dlaczego nie bandyta. Symulacja na zmierzonej siatce 480 specyfikacji
(analysis/search_simulation.py, 150 powtórzeń, 3 zbiory) — luka do optimum siatki:

    budżet             10        20        40
    las losowy    -0.0194   -0.0108   -0.0050
    TPE           -0.0218   -0.0130   -0.0084
    losowy        -0.0211   -0.0143   -0.0094
    bandyta       -0.0266   -0.0165   -0.0108     <- najgorszy przy każdym budżecie

Potwierdzone na działającym systemie: bandyta `thompson` wobec ramienia `random`
bez uczenia dał różnicę -0.0001 (Wilcoxon p = 0.70, n = 8 par).

Brak funkcji nagrody. Las uczy się zmierzonego accuracy wprost, więc nie ma czego
kształtować ani strojić — a to właśnie kształt nagrody okazał się źródłem asymetrii
(zakres [-1.000, +0.155] przy headroom).
"""

import numpy as np

from mlagents.surrogate.space import FIELDS, enumerate_specs, spec_key

KAPPA = 1.0            # waga niepewności; 1.0 użyte w symulacji
N_TREES = 60
MIN_OBSERVATIONS = 4   # poniżej tego las nie ma z czego przewidywać

# Kodowanie wejscia lasu. Porzadkowe nadaje wartosciom kategorycznym sztuczna kolejnosc:
# drzewo dzieli warunkiem `sampler <= 1.5`, co grupuje {brak, SMOTE} razem wylacznie
# dlatego, ze tak leza na liscie. Zmierzone na siatce 480 (40 seedow):
#
#   budzet 15   cmc +0,0143 (dochodzi do optimum)   mfeat 0,0000   steel -0,0015
#   budzet 30   0,0000 na wszystkich trzech - oba kodowania wysycaja przestrzen
#
# Roznica ujawnia sie tylko PONIZEJ progu wysycenia, ale "jeden z n" jest poprawne
# konstrukcyjnie i w punkcie pracy (budzet 30) nic nie kosztuje.
DEFAULT_ENCODING = "onehot"


class SurrogateController:
    """Wybiera kolejną specyfikację do zmierzenia. Nie wywołuje modelu językowego."""

    name = "surrogate"

    def __init__(self, space: dict, seed: int | None = None, kappa: float = KAPPA,
                 encoding: str = DEFAULT_ENCODING):
        self.space = space
        self.kappa = kappa
        self.encoding = encoding
        self.rng = np.random.RandomState(seed)
        self.candidates = enumerate_specs(space)
        self.codes = {f: {v: i for i, v in enumerate(space[f])} for f in FIELDS}
        self.observations: list[tuple[tuple, float]] = []
        # Specyfikacje niewykonalne na TYM zbiorze — np. ADASYN przy klasach prawie
        # zrownowazonych ("No samples will be generated with the provided ratio
        # settings"). Trzymane osobno: wykluczone z kandydatow, ale NIE podawane
        # lasowi, zeby nie zatruwac modelu wartoscia zastepcza. Bez tego ta sama
        # niewykonalna kombinacja moze byc wybierana w kolko.
        self.failed: set[tuple] = set()

    # --- kodowanie ---------------------------------------------------------
    def _encode(self, spec: dict) -> list[float]:
        """Porzadkowe albo "jeden z n".

        Kodowanie porzadkowe nadaje wartosciom kategorycznym sztuczna kolejnosc: drzewo
        dzieli warunkiem `sampler <= 1.5`, co grupuje {brak, SMOTE} razem wylacznie
        dlatego, ze tak leza na liscie. "Jeden z n" tego nie robi, ale rozdyma wejscie
        z 4 do 19 wymiarow - a obserwacji bywa 6. Ktore wygrywa, rozstrzyga pomiar.
        """
        if self.encoding == "onehot":
            out = []
            for f in FIELDS:
                idx = self.codes[f].get(spec.get(f), -1)
                out += [1.0 if i == idx else 0.0 for i in range(len(self.space[f]))]
            return out
        return [float(self.codes[f].get(spec.get(f), -1)) for f in FIELDS]

    @property
    def evaluated(self) -> set:
        return {k for k, _ in self.observations} | self.failed

    # --- uczenie -----------------------------------------------------------
    def observe(self, spec: dict, score: float) -> None:
        """Zapisuje zmierzony wynik. Bez nagrody — accuracy wprost.

        Brak wyniku oznacza, ze specyfikacja jest na tym zbiorze niewykonalna;
        trafia na liste odrzuconych, zeby nie byla wybierana ponownie.
        """
        key = spec_key(spec)
        if score is None or not np.isfinite(score):
            self.failed.add(key)
            return
        self.observations.append((key, float(score)))

    def seed_from_portfolio(self, results: list[dict], model_key: str = "model",
                            scaler_key: str = "scaler") -> int:
        """Wyniki sondy jako plan startowy. SMAC i tak wymaga punktów początkowych,
        a sonda daje systematyczne pokrycie zamiast losowania."""
        added = 0
        for r in results or []:
            spec = {"scaler": _match(self.space["scaler"], r.get(scaler_key)),
                    "selector": None, "sampler": None, "decision": None,
                    "model": _match(self.space["model"], r.get(model_key))}
            if spec["model"] and spec_key(spec) not in self.evaluated:
                self.observe(spec, r.get("accuracy"))
                added += 1
        return added

    def _incumbent(self) -> dict | None:
        """Najlepsza zaobserwowana specyfikacja (None, gdy brak udanych obserwacji)."""
        if not self.observations:
            return None
        key, _ = max(self.observations, key=lambda kv: kv[1])
        return dict(zip(FIELDS, key))

    def _uncovered_values(self) -> dict[str, list]:
        """Wartosci pol, ktorych nie zmierzono ANI RAZU.

        Las nie ekstrapoluje. Wartosc nigdy nie widziana ma w danych uczacych kolumne
        stale zerowa, wiec drzewa po niej nie dziela — wszystkie takie wartosci sa dla
        modelu nierozroznialne i dostaja srednia z obszaru, ktory zna. Gorzej: robi to
        z NISKA niepewnoscia, wiec `przewidywanie + niepewnosc` nigdy ich nie wybierze.

        Zmierzone po zasianiu sonda na cmc: SVC (zmierzony) 0,5403 +/- 0,0166, a XGBoost,
        CatBoost, LightGBM i MLP wszystkie 0,5182 +/- 0,0173 — identycznie, bo las ich nie
        odroznia. Skutkiem bylo to, ze rozszerzenie przestrzeni o piec modeli nie zmienilo
        NICZEGO: ramie ze stala lista przez 30 iteracji nie sprobowalo ani jednego z nich.

        Dlatego kazda wartosc dostaje najpierw jeden pomiar, zanim las zacznie o niej
        sadzic. To jest zwykle pokrycie planu eksperymentu, nie heurystyka.
        """
        seen = {f: set() for f in FIELDS}
        for key, _ in self.observations:
            for f, v in zip(FIELDS, key):
                seen[f].add(v)
        return {f: [v for v in self.space[f] if v not in seen[f]] for f in FIELDS}

    # --- wybór -------------------------------------------------------------
    def select(self) -> tuple[dict, dict]:
        """(specyfikacja, diagnostyka). Poniżej progu obserwacji — losowo."""
        remaining = [s for s in self.candidates if spec_key(s) not in self.evaluated]
        if not remaining:
            return dict(self.candidates[0]), {"reason": "przestrzeń wyczerpana"}

        if len(self.observations) < MIN_OBSERVATIONS:
            pick = remaining[self.rng.randint(len(remaining))]
            return dict(pick), {"reason": "plan startowy (za mało obserwacji)",
                                "n_observations": len(self.observations)}

        # Pokrycie: kazda wartosc pola co najmniej raz, zanim las o niej zawyrokuje.
        # Nowa wartosc jest mierzona w kontekscie NAJLEPSZEJ znanej specyfikacji (zmiana
        # jednego czynnika od lidera), nie w losowym. Zmierzone na cmc: mixed_type_encoder
        # trafil do pary z SelectFromModel + SMOTETomek + ExtraTrees (0,4989) i las nauczyl
        # sie, ze komponent jest zly - a wynik mowil o towarzyszach.
        uncovered = self._uncovered_values()
        incumbent = self._incumbent()
        for field in FIELDS:
            for value in uncovered[field]:
                kandydaci = [s for s in remaining if s.get(field) == value]
                if not kandydaci:
                    continue
                pick = None
                if incumbent:
                    wanted = {**incumbent, field: value}
                    pick = next((s for s in kandydaci if spec_key(s) == spec_key(wanted)), None)
                context = "od lidera" if pick else "losowy kontekst"
                if pick is None:
                    pick = kandydaci[self.rng.randint(len(kandydaci))]
                zostalo = sum(len(v) for v in uncovered.values())
                return dict(pick), {
                    "reason": f"pokrycie: {field}={_short(value)} nigdy nie mierzone ({context})",
                    "n_uncovered": zostalo, "n_observations": len(self.observations),
                    "n_remaining": len(remaining)}

        from sklearn.ensemble import RandomForestRegressor
        X = np.array([self._encode(dict(zip(FIELDS, k))) for k, _ in self.observations], float)
        y = np.array([v for _, v in self.observations], float)
        forest = RandomForestRegressor(n_estimators=N_TREES, random_state=0, n_jobs=1).fit(X, y)

        Xc = np.array([self._encode(s) for s in remaining], float)
        preds = np.stack([t.predict(Xc) for t in forest.estimators_])
        mu, sigma = preds.mean(0), preds.std(0)
        score = mu + self.kappa * sigma
        i = int(np.argmax(score))
        return dict(remaining[i]), {
            "reason": "model zastępczy", "predicted": float(mu[i]),
            "uncertainty": float(sigma[i]), "acquisition": float(score[i]),
            "n_observations": len(self.observations), "n_remaining": len(remaining),
        }

    def snapshot(self) -> dict:
        y = [v for _, v in self.observations]
        return {"n_observations": len(y), "best": max(y) if y else None,
                "n_failed": len(self.failed), "n_candidates": len(self.candidates),
                "n_uncovered": sum(len(v) for v in self._uncovered_values().values())}

    def to_dict(self) -> dict:
        return {"controller": self.name,
                "observations": [[list(k), v] for k, v in self.observations],
                "failed": [list(k) for k in self.failed]}

    def from_dict(self, d: dict) -> None:
        self.observations = [(tuple(k), v) for k, v in d.get("observations", [])]
        self.failed = {tuple(k) for k in d.get("failed", [])}


def _short(v) -> str:
    return v.rsplit(".", 1)[-1] if isinstance(v, str) else str(v)


def _match(values: list, name: str | None) -> str | None:
    """Nazwa krótka (z sondy) -> pełna ścieżka w przestrzeni."""
    if not name:
        return None
    for v in values:
        if v and v.rsplit(".", 1)[-1] == name:
            return v
    return None
