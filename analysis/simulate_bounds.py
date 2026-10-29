"""Badanie Z2: symulacja Twierdzen 2, 3 i 4 z docs/czytaj/14_teoria_zbieznosci.md.

Instancja lancuchowa z dok. 14 §6.1: K akcji, m bram, przed i-tym sukcesem jedyna akcja
poprawiajaca to ukryte j_i (jednostajne, niezalezne), wykonanie j_i daje sukces z p.
Sterownik widzi, czy padl sukces, i ktora akcja zostala wykonana (odcisk kodu).

Sprawdzamy granice z twierdzen na sterownikach i kanalach, ktore twierdzenia obejmuja.
Naruszenie liczymy konserwatywnie: dopiero gdy CALY przedzial ufnosci 99,9% lezy po zlej
stronie granicy. Liczba sprawdzen jest duza, wiec pojedyncze otarcie o granice przy
granicy osiaganej z rownoscia (np. Tw. 2 dla sterownika jednostajnego w F0) jest oczekiwane
i widac je w kolumnie "wykorzystanie".

Kanaly (co dzieje sie z zamowieniem u_t):
    F0      wykonane z eps, inaczej runda przepada (brak swiezej proby)
    F1      wykonane z eps, inaczej powtarza sie ostatnia wykonana akcja (swieza proba)
    subst   wykonane z eps, inaczej z sigma wykonuje sie inna akcja (jednostajnie), inaczej nic
    rot     F0 z eps malejacym z liczba zamowien tej samej akcji: max(eps, EPS0 * r^n);
            to model zmierzonego 'gnicia' (0,926 przy pierwszym zamowieniu, 0,435 po pieciu)

Sterowniki:
    uniform        jednostajny (eta = 1)
    floor_fixed    podloga eta, poza nia zawsze akcja 0 - przeciwnik dla Tw. 2
    floor_ts       podloga eta, poza nia Thompson na posteriorach sukcesu wykonanych akcji
    cyclic         0, 1, ..., K-1 w kolko, niezaleznie od wykonania
    cyclic_hold    strategia z dowodu Tw. 4(b): zamawiaj a az sie wykona, trzymaj L = ceil(1/p)

Uzycie: python -m analysis.simulate_bounds [--reps 20000] [--workers 8]
"""

import argparse
import hashlib
import json
import re
from concurrent.futures import ProcessPoolExecutor
from math import ceil, e as E_NUM, factorial, sqrt

import numpy as np
from scipy import stats

from analysis.convergence_bounds import ETA, K, P_LCB

Z = 3.2905                 # dwustronny przedzial 99,9%
EPS0, ROT = 0.926, 0.86    # gnicie: 0,926 * 0,86^5 = 0,435, jak w pomiarze (dok. 14 §6.5)
SIGMA = 0.5                # udzial nieudanych zamowien konczacych sie podstawieniem
MAX_STEPS = 2_000_000


def kappa(channel: str, eps: float) -> float:
    """Gorne ograniczenie prawdopodobienstwa swiezej proby w rundzie (dok. 14 §6.1)."""
    return {"F0": eps, "F1": 1.0, "subst": eps + (1 - eps) * SIGMA, "rot": max(EPS0, eps)}[channel]


def simulate(controller: str, channel: str, eps: float, p: float, m: int, reps: int,
             seed: int, eta: float = ETA) -> np.ndarray:
    """Czasy tau (liczba rund do m-tego sukcesu) dla `reps` niezaleznych instancji."""
    rng = np.random.default_rng(seed)
    j = rng.integers(K, size=reps)                  # ukryta akcja biezacej bramy
    gate = np.zeros(reps, dtype=int)
    tau = np.zeros(reps, dtype=int)
    e_prev = np.full(reps, -1)                      # ostatnia wykonana akcja (F1)
    n_ord = np.zeros((reps, K), dtype=int)          # zamowienia danej akcji (gnicie)
    alpha = np.ones((reps, K))
    beta = np.ones((reps, K))
    cyc = np.zeros(reps, dtype=int)                 # wskaznik cyklu
    hold = np.zeros(reps, dtype=int)                # rundy trzymania w cyclic_hold (0 = szukanie)
    L = ceil(1 / p)
    act = np.arange(reps)

    for t in range(MAX_STEPS):
        if act.size == 0:
            break
        n = act.size
        # --- sterownik
        if controller == "uniform":
            u = rng.integers(K, size=n)
        elif controller in ("floor_fixed", "floor_ts"):
            if controller == "floor_fixed":
                u = np.zeros(n, dtype=int)
            else:
                u = np.argmax(rng.beta(alpha[act], beta[act]), axis=1)
            podloga = rng.random(n) < eta
            u[podloga] = rng.integers(K, size=int(podloga.sum()))
        elif controller in ("cyclic", "cyclic_hold"):
            u = cyc[act] % K
        else:
            raise ValueError(controller)

        # --- kanal
        r = rng.random(n)
        if channel == "rot":
            eff = np.maximum(eps, EPS0 * ROT ** n_ord[act, u])
            n_ord[act, u] += 1
        else:
            eff = eps
        ok = r < eff
        e = np.where(ok, u, -1)
        if channel == "F1":
            e = np.where(ok, u, e_prev[act])
        elif channel == "subst":
            podst = (~ok) & (rng.random(n) < SIGMA)
            inna = (u + 1 + rng.integers(K - 1, size=n)) % K
            e = np.where(podst, inna, e)
        e_prev[act] = np.where(e >= 0, e, e_prev[act])

        # --- ocena
        sukces = (e == j[act]) & (rng.random(n) < p)

        # --- uczenie sterownika
        if controller == "floor_ts":
            w = e >= 0
            ia, ea = act[w], e[w]
            alpha[ia, ea] += sukces[w]
            beta[ia, ea] += ~sukces[w]
        elif controller == "cyclic":
            cyc[act] += 1
        elif controller == "cyclic_hold":
            h = hold[act]
            szuka = h == 0
            # szukanie: wykonanie zamowionej akcji otwiera trzymanie przez L rund
            start = szuka & (e == u)
            h = np.where(start, L, h)
            # trzymanie: kazda runda zuzywa jedna z L; po ostatniej - nastepna akcja
            trzyma = ~szuka
            h = np.where(trzyma, h - 1, h)
            koniec = trzyma & (h == 0)
            cyc[act] += koniec
            hold[act] = h

        # --- bramy
        if sukces.any():
            ia = act[sukces]
            gate[ia] += 1
            gotowe = gate[ia] >= m
            tau[ia[gotowe]] = t + 1
            nowe = ia[~gotowe]
            j[nowe] = rng.integers(K, size=nowe.size)
            if controller == "floor_ts":           # sukces widac, wiec posterior bramy sie zeruje
                alpha[nowe] = 1.0
                beta[nowe] = 1.0
            if controller == "cyclic_hold":
                cyc[nowe] = 0
                hold[nowe] = 0
            act = act[gate[act] < m]
    else:
        raise RuntimeError("przekroczono MAX_STEPS")
    return tau


# ------------------------------------------------------------------ granice

def tw2(eta: float, eps_min: float, p: float, m: int) -> dict:
    q = eta * eps_min * p / K
    return {"q": q, "E_gorna": m / q, "ogon": lambda T: stats.binom.cdf(m - 1, T, q)}


def tw3(kap: float, p: float, m: int) -> dict:
    c = kap * p / K
    nn = int(1 / c)
    return {"c": c, "E_dolna": m * (nn + 1) * (1 - c * nn / 2),
            "E_dolna_prosta": m * K / (2 * kap * p),
            "sufit": lambda T: (c * T) ** m / factorial(m) if c * T <= 1 else float("nan"),
            "T_ogona": max(1, int(1 / (2 * c)))}


def tw4_f1_gorna(eps: float, p: float) -> float:
    return E_NUM / (E_NUM - 1) * K * (1 / p + 1 / eps + 1)


def wilson(k: int, n: int, z: float = Z) -> tuple[float, float]:
    ph = k / n
    d = 1 + z * z / n
    srodek = (ph + z * z / (2 * n)) / d
    pol = z * sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return srodek - pol, srodek + pol


def ocen(cell: dict, tau: np.ndarray) -> list[dict]:
    """Wszystkie granice, ktore obejmuja dana komorke; kazda z werdyktem."""
    ctrl, ch, eps, p, m, eta = (cell[k] for k in ("controller", "channel", "eps", "p", "m", "eta"))
    n = tau.size
    sr = float(tau.mean())
    pol = Z * float(tau.std(ddof=1)) / sqrt(n)
    out = []

    def dodaj(nazwa, granica, kierunek, empir, lo, hi):
        # kierunek "<=": empir ma byc <= granica; naruszenie gdy lo > granica
        narusz = lo > granica if kierunek == "<=" else hi < granica
        out.append({"granica": nazwa, "kierunek": kierunek, "wartosc_granicy": granica,
                    "empir": empir, "lo": lo, "hi": hi,
                    "wykorzystanie": empir / granica if granica else float("nan"),
                    "naruszenie": bool(narusz)})

    # Tw. 2: sterownik z podloga eta (jednostajny to eta = 1), eps_min punktowe
    eta_ctrl = {"uniform": 1.0, "floor_fixed": eta, "floor_ts": eta}.get(ctrl)
    if eta_ctrl is not None:
        g = tw2(eta_ctrl, eps, p, m)
        dodaj("Tw2 E[tau] <= m/q", g["E_gorna"], "<=", sr, sr - pol, sr + pol)
        for T in (25, int(round(g["E_gorna"]))):
            k = int((tau > T).sum())
            lo, hi = wilson(k, n)
            dodaj(f"Tw2 P(tau>{T}) <= P(Bin<m)", g["ogon"](T), "<=", k / n, lo, hi)

    # Tw. 3: kazdy sterownik, kappa z kanalu
    d = tw3(kappa(ch, eps), p, m)
    dodaj("Tw3 E[tau] >= m*sum(1-cs)+", d["E_dolna"], ">=", sr, sr - pol, sr + pol)
    for T in (25, d["T_ogona"]):
        if d["c"] * T <= 1:
            k = int((tau <= T).sum())
            lo, hi = wilson(k, n)
            dodaj(f"Tw3 P(tau<={T}) <= (cT)^m/m!", d["sufit"](T), "<=", k / n, lo, hi)

    # Tw. 4(b) dla F1, m = 1: dolna druga galaz i gorna strategii cyklicznej
    if ch == "F1" and m == 1:
        dodaj("Tw4b E[tau] >= K/(2 eps)", K / (2 * eps), ">=", sr, sr - pol, sr + pol)
        if ctrl == "cyclic_hold":
            dodaj("Tw4b E[tau] <= e/(e-1) K(1/p+1/eps+1)", tw4_f1_gorna(eps, p), "<=",
                  sr, sr - pol, sr + pol)
    return out


def komorki(reps: int) -> list[dict]:
    p = P_LCB[0.005]
    out = []
    for ch in ("F0", "F1", "subst", "rot"):
        for eps in (0.807, 0.586, 0.3, 0.1, 0.05):
            for m in (1, 3):
                for ctrl in ("uniform", "floor_fixed", "floor_ts", "cyclic", "cyclic_hold"):
                    # cyclic_hold to strategia dla F1; podloga 0,1 przy eps 0,05 i m = 3
                    # to ~25 000 rund sredniego czasu - pomijamy, nic nowego nie wnosi
                    if ctrl == "cyclic_hold" and ch != "F1":
                        continue
                    if ctrl.startswith("floor") and eps < 0.1 and m == 3:
                        continue
                    out.append({"controller": ctrl, "channel": ch, "eps": eps, "p": p, "m": m,
                                "eta": ETA, "reps": reps})
    return out


def licz(cell: dict) -> dict:
    # ziarno z opisu komorki, niezalezne od PYTHONHASHSEED
    opis = json.dumps([cell[k] for k in ("controller", "channel", "eps", "m")]).encode()
    seed = int.from_bytes(hashlib.sha256(opis).digest()[:4], "little") ^ 20261029
    tau = simulate(cell["controller"], cell["channel"], cell["eps"], cell["p"], cell["m"],
                   cell["reps"], seed, cell["eta"])
    return {**cell, "E_tau": float(tau.mean()), "sprawdzenia": ocen(cell, tau)}


def _kontrola(i: int) -> np.ndarray:
    return simulate("uniform", "F0", 0.3, P_LCB[0.005], 3, 50000, 7000 + i)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=20000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--json", default=None, help="zapisz wszystkie wyniki do pliku")
    args = ap.parse_args(argv)

    cells = komorki(args.reps)
    with ProcessPoolExecutor(args.workers) as ex:
        wyniki = list(ex.map(licz, cells))

    print(f"K={K}, p={P_LCB[0.005]} (Delta=0,005), eta={ETA}, powtorzen na komorke={args.reps}, "
          f"przedzialy 99,9%, kanal rot: {EPS0}*{ROT}^n, subst: sigma={SIGMA}\n")
    wszystkie = [s | {k: w[k] for k in ("controller", "channel", "eps", "m")}
                 for w in wyniki for s in w["sprawdzenia"]]
    narusz = [s for s in wszystkie if s["naruszenie"]]

    print(f"{'granica':42}{'liczba':>8}{'naruszen':>10}{'max wykorz.':>13}{'min wykorz.':>13}")
    def rodzaj(s):                                    # T w ogonach nie rozroznia granic
        return re.sub(r"tau(<=|>)\d+", r"tau\1T", s["granica"])
    rodzaje = sorted({rodzaj(s) for s in wszystkie})
    for r in rodzaje:
        grupa = [s for s in wszystkie if rodzaj(s) == r]
        w = [s["wykorzystanie"] for s in grupa if s["wykorzystanie"] == s["wykorzystanie"]]
        print(f"{r:42}{len(grupa):>8}{sum(s['naruszenie'] for s in grupa):>10}"
              f"{max(w):>13.3f}{min(w):>13.3f}")
    print(f"\nRAZEM: {len(wszystkie)} sprawdzen, {len(narusz)} naruszen")
    for s in narusz:
        print(f"  NARUSZENIE {s['granica']}: {s['controller']}/{s['channel']} eps={s['eps']} m={s['m']}"
              f"  empir={s['empir']:.4g} [{s['lo']:.4g}, {s['hi']:.4g}]  granica={s['wartosc_granicy']:.4g}")

    print("\n=== E[tau] przy m = 1 (wielokrotnosc K/(eps p), czyli gornej granicy F0 dla eta = 1)")
    print(f"{'kanal':7}{'eps':>7}" + "".join(f"{c:>13}" for c in
                                            ("uniform", "floor_fixed", "floor_ts", "cyclic", "cyclic_hold")))
    for ch in ("F0", "F1", "subst", "rot"):
        for eps in (0.807, 0.586, 0.3, 0.1, 0.05):
            wiersz = f"{ch:7}{eps:>7}"
            for c in ("uniform", "floor_fixed", "floor_ts", "cyclic", "cyclic_hold"):
                w = [x for x in wyniki if (x["controller"], x["channel"], x["eps"], x["m"]) == (c, ch, eps, 1)]
                wiersz += f"{w[0]['E_tau'] * eps * P_LCB[0.005] / K:>13.3f}" if w else f"{'-':>13}"
            print(wiersz)

    print("\n=== ciasnosc Tw. 4 (m = 1, czynnik przy K): granice wobec najlepszego sterownika")
    p = P_LCB[0.005]
    print(f"{'eps':>7}{'F0 dolna':>10}{'F0 najl.':>10}{'F0 gorna':>10}{'F1 dolna':>10}{'F1 najl.':>10}"
          f"{'F1 gorna':>10}{'F0n/dol':>9}{'F1n/dol':>9}{'F1g/n':>8}{'F0n/F1n':>9}{'F0n/jedn':>10}")
    for eps in (0.807, 0.586, 0.3, 0.1, 0.05):
        def najl(ch):
            return min(x["E_tau"] for x in wyniki if (x["channel"], x["eps"], x["m"]) == (ch, eps, 1)) / K

        def jedn(ch):
            return next(x["E_tau"] for x in wyniki
                        if (x["controller"], x["channel"], x["eps"], x["m"]) == ("uniform", ch, eps, 1)) / K
        f0d, f0n, f0g = 1 / (2 * eps * p), najl("F0"), 1 / (eps * p)
        f1d, f1n, f1g = max(1 / (2 * p), 1 / (2 * eps)), najl("F1"), tw4_f1_gorna(eps, p) / K
        print(f"{eps:>7}{f0d:>10.2f}{f0n:>10.2f}{f0g:>10.2f}{f1d:>10.2f}{f1n:>10.2f}{f1g:>10.2f}"
              f"{f0n / f0d:>9.2f}{f1n / f1d:>9.2f}{f1g / f1n:>8.2f}{f0n / f1n:>9.2f}{f0n / jedn('F0'):>10.3f}")

    # Kontrola symulatora na przypadku o znanej odpowiedzi: sterownik jednostajny w F0 to
    # proby Bernoulliego(c), wiec tau ~ ujemny dwumianowy, P(tau <= T) = P(Bin(T, c) >= m).
    c = 0.3 * p / K
    with ProcessPoolExecutor(args.workers) as ex:
        tau = np.concatenate(list(ex.map(_kontrola, range(8))))
    k = int((tau <= 25).sum())
    lo, hi = wilson(k, tau.size)
    print(f"\n=== kontrola symulatora: uniform/F0, eps=0,3, m=3, {tau.size} powtorzen")
    print(f"E[tau] = {tau.mean():.2f}, dokladnie 3/c = {3 / c:.2f}")
    dokl, gran = 1 - stats.binom.cdf(2, 25, c), (c * 25) ** 3 / 6
    print(f"P(tau<=25) = {k / tau.size:.3e} [{lo:.3e}, {hi:.3e}], dokladnie "
          f"{dokl:.3e}, granica Tw. 3 {gran:.3e} (dokladny ogon = {dokl / gran:.3f} granicy)")

    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(wyniki, f, indent=1, default=float)
    return 1 if narusz else 0


if __name__ == "__main__":
    raise SystemExit(main())
