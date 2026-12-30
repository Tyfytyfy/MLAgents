# Protokół badania: artykuł do PAR (wersja 2)

**Status: ZAMROŻONY 6.12.2026** (wersja 2.3), po trzech rundach walidacji: badacz literatury, krytyk i recenzent
(część 14), i po decyzjach autora (część 15). Zamrożony przed liczeniem hipotez i przed zebraniem danych E. Każda późniejsza zmiana idzie wyłącznie jako datowany wpis w części 13.
Zastępuje `plan_analizy.md` (wersja 1, zostaje jako historia) i wciela `rekomendacja_ukladu.md`.

## 1. Pytanie, wkład i ujęcie

**Tytuł roboczy.**
- PL: „Wierność językowego elementu wykonawczego w agentowej pętli AutoML” (68 znaków).
- EN: „Fidelity of an LLM actuator in an agentic AutoML loop” (53 znaki).

**Wkład.** Przyrząd (detektor AST) jest środkiem pomiaru. Wkładem są:
1. **Pomiar wierności** językowego elementu wykonawczego wobec akcji sterownika: jak bardzo odbiega od 1, jak zależy
   od akcji i od stanu. Pomiar idzie przyrządem walidowanym wobec oceny ludzkiej, z budżetem niepewności: trafność,
   PPV i NPV dla miar „wykonana” i „czysto”.
2. **Interwencja**, czyli pętla wewnętrzna weryfikacji wykonania (ramię ENF).
   - Wartością zadaną jest akcja `a`, pomiarem zbiór wykonanych akcji `D`, a regulatorem odrzucenie kodu
     z informacją zwrotną.
   - Odpowiednik w automatyce: ustawnik pozycyjny zaworu, czyli pętla wewnętrzna kompensująca nieidealność siłownika.
   - Mierzymy zysk wierności według oceny niezależnej od detektora oraz cenę w dostępności i w tokenach.

**Pytania.**
- **Q1 (wierność).** Na ile model wykonuje akcję zamówioną przez sterownik i od czego to zależy (P4, A3, A4)?
- **Q2 (interwencja).** Czy ENF podnosi wierność i za jaką cenę w dostępności i w koszcie (E1–E6)?
- **Q3 (niezawodność).** Czy dostępność pętli pogarsza się w rundach (P2) i jak wygląda proces uszkodzeń i odtwarzania
  (A1, A2)?
  - Naprawa i klasy porażek są już w pracy konferencyjnej (WorldCIST'27, RQ2 i RQ4), więc tutaj służą tylko za tło
    (P1 opisowo).
  - WorldCIST RQ1 („wykonawcy realizują otrzymany plan”) dotyczy planu w iteracji 0. Q1 dotyczy akcji sterownika
    w rundach 1–7, czyli innego wejścia, innego przyrządu i innego okresu pracy pętli.

**Pojęcia.**
- **Naprawa w rundzie** to odtwarzanie po uszkodzeniu (redundancja czasowa). Nie jest to pętla kaskadowa. Pętlą
  wewnętrzną w sensie automatyki jest dopiero ENF.
- **Element wykonawczy o wierności < 1** to częściowe uszkodzenie elementu wykonawczego w rozumieniu sterowania
  odpornego na uszkodzenia. Opisuje je stochastyczna i zależna od stanu macierz pomyłek P(D | a, stan).

**Teoria sterownika** (`docs/czytaj/08_teoria.md`, `docs/czytaj/14_teoria_zbieznosci.md`).
- Księgowanie nagrody na zamówionej akcji jest poprawne: daje bandytę nad ramionami efektywnymi (dok. 08). Lemat 3.5
  mówi, że wymuszanie wykonania opłaca się dopiero przy T > T*.
- Tw. 2 (dok. 14) nie wymaga stacjonarności. Wymaga natomiast punktowo ε_min > 0 dla każdej historii (Z2), a tego nie
  umiemy dziś certyfikować (dok. 14, §6.5 i §10 pkt 9). Nasze pomiary dają oszacowanie ε i jego zmienności. Nie
  dowodzą, że Z2 jest spełnione.
- (Z2) dotyczy pojedynczej wykonanej akcji e_t. Przy zbiorach D właściwym odniesieniem jest wariant łączny p̃
  (dok. 14, l. 221–225).
- Pętla działa w trybie maski `feasibility_only` (`cross_replay.py`, l. 156), a (Z1) wymaga, by k*_t ∈ A(D_t)
  (dok. 14, §10 pkt 6). Zapisujemy to jako ograniczenie.
- Gwarancje żalu Thompsona dla ramion efektywnych (dok. 08) zakładają stacjonarny rozkład nagrody.
  - W pętli budującej na liderze nagroda jest niestacjonarna **niezależnie od wierności**, bo kod rundy k wychodzi
    od lidera.
  - Zależność wierności od stanu dokłada drugie źródło niestacjonarności (A4).
- **Terminologia:**
  - mówimy o „niejednoznaczności przypisania nagrody” (rundy z D ≠ {a}), nie o „skażeniu nagrody”;
  - tryby przypisania nagrody nazywamy za Della Penna i in. (2016): *Chosen* (tak działa pętla), *Comply* (tylko
    rundy zgodne) i *Actual* (nagroda do wykonanych akcji). Gwarancje zachowuje tylko *Chosen*.

**Charakter pracy.** Artykuł łączy dwie części:
1. analizę wtórną danych M oraz nieanalizowanych dotąd powtórzeń R;
2. nowy eksperyment interwencyjny E z kontrolą prowadzoną jednocześnie.

**Objętość** (40 000 znaków). W tekście głównym: przyrząd i V1, Q1 (P4, A3, A4), Q2 (E1–E5), Q3 (P2, A1 skrótowo).
Do materiałów dodatkowych: R1, L, E6, P3, A2, P1, pełne tabele A3 i A4.

## 2. Dane

| Id | Katalog (serwer GPU, `~/MLAgents/results/`) | Skład | Stan 6.12 | Rola |
|---|---|---|---|---|
| **M** | `worldcist/main_merged`; pliki kodu i logi w `worldcist/main` i `worldcist/main_north2` | 25 par planista × wykonawca, 6 zbiorów OpenML-CC18 × 2 podziały (s0, s1), 1 przebieg, rundy 0–7. Razem 300 przebiegów. North na podziale s0 z powtórki po poprawce parsera | zebrane, częściowo widziane (część 10) | dane odkrywcze, tło, opis |
| **R** | `worldcist/repeat_par`; pliki kodu i logi losowania 0 w `worldcist/main` | 5 modeli na przekątnej, 6 zbiorów, s0, losowania 0–3, plan zamrożony. Razem 120 przebiegów, z tego 8 bez kodu (nieudany plan North dla eucalyptus i mfeat-zernike) | zebrane 4.12. Obejrzane tylko: liczba wierszy, klucze, nieudane plany i SD `iter_ok₁₋₇` w blokach dla Qwen3.8 i North (do mocy, część 5.4) | **potwierdzające** dla P2–P4 (losowania 1–3, 84 przebiegi z kodem); R1; kontrola drugorzędna i pomiar dryfu dla E |
| **E** | `par/enf` (nowy) | część 6 | do zebrania | Q2 |
| **L** | `par/leak_control` (nowy) | część 7 | do zebrania (CPU) | przyrząd: test wycieku |

**Wersje kodu.**
- **Obraz sprzed poprawki parsera** (`3b2fd87`/`d7e0af0`). Z kodu uruchomieniowego od `c54f738` różni się tylko
  plikiem `mlagents/utils/extract_json.py`. Na nim szły:
  - M, podział s0, 4 wykonawców poza Northem;
  - R, losowanie 0.
- **Commit `c54f738`.** Na nim szły:
  - M, podział s1;
  - powtórka North na s0;
  - R, losowania 1–3.
- **E:** `c54f738` z jedną zmianą opisaną w części 6.2.

**Wspólne parametry.**
- Temperatura 0,7 dla wszystkich ról.
- `MAX_DEBUG = 3`, czyli najwyżej 3 wykonania w rundzie (1 + 2 naprawy).
- Limit wykonania 300 s.
- Ziarno sterownika i ziarna wywołań LLM wyprowadzone z pełnego klucza przebiegu (`cross_replay.py`, l. 385 i 407;
  `mlagents/llm.py`, l. 125–130).
- Modele lokalne w Ollamie, wagi 4-bit.

**Przebiegi z nieudanym planem** nie mają kodu. Wypadają ze wszystkich analiz rund, a ich liczbę raportujemy.

## 3. System pomiarowy

### 3.1 Detektor wykonanych akcji (przyrząd główny)

**Wersja zamrożona:** `mlagents/control/action_detector.py` z commitu `c909599` (SHA-256 `d683644272b46cfc…`,
sprawdzone 6.12). Każda późniejsza zmiana detektora to odstępstwo; wtedy wynik raportujemy dla obu wersji.

**Pomiar w rundzie.**
- `D = detect_actions(lider, kod)` liczymy na **obu tekstach po podmianie protokołu ewaluacji** (postać plików
  `code_*.py`), tak jak w walidacji. `None` oznacza kod nieparsowalny.
- Kod oceniany w rundzie to ostatni kod wykonany w tej rundzie, w obu ramionach. W ENF raportujemy dodatkowo pierwszy
  zaakceptowany kod.

**Kategorie.**
- **wykonana:** `a ∈ D`;
- **czysto (ściśle):** `D = {a}`;
- **czysto (wąsko):** `a ∈ D` i `D ∖ A(a) ⊆ {a}`.

**Zbiór A(a)** ma jedną pozycję: A(`ALGORITHM_SELECTION`) = {class_balancing}. Dla pozostałych akcji A(a) = ∅.
- Przy zmianie algorytmu dopuszczamy **każdą** zmianę balansowania widzianą przez detektor, także dodanie samplera
  (`action_detector.py`, l. 237–238). Ta sama definicja obowiązuje w detektorze, w warunku ENF i w instrukcji
  oceniania (dodatek A.1).
- Motywacja: część takich zmian to artefakt przyrządu. Detektor przypisuje balansowaniu argumenty `BALANCING_KWARGS`
  (l. 47–48: `class_weight`, `scale_pos_weight`, `auto_class_weights`, `is_unbalance`, `class_weights`,
  `sample_weight`), a nowa rodzina modelu je przepisuje. Z danych M nie da się oddzielić tej części od świadomego
  dodania samplera, więc nie twierdzimy, że całe A(a) wynika z budowy przyrządu.
- **Ujawnienie:** A(a) ustaliliśmy po obejrzeniu M. W M „tylko zamówiona” dla zmiany algorytmu wynosi 31/182 = 17%,
  a w 95/182 = 52% rund zmianie algorytmu towarzyszy balansowanie.
- **W wersji 2.1 rozważaliśmy szersze A(a).** Usunęliśmy z niego:
  - skaler: nie ma uzasadnienia w budowie przyrządu;
  - HYPERPARAMETERS przy zmianie algorytmu i ALGORITHM_SELECTION przy zespole: detektor z konstrukcji ich razem nie
    zgłasza (l. 249–255);
  - pozycję dla reguły decyzyjnej: nie ma uzasadnienia a priori.
- To **nie** jest `STRICT_ALLOWED` z `strategy_contract.py`. Tamten zbiór dotyczy pól regexu, a nie akcji detektora.
- **Wersja wąska jest główna, ścisła idzie obok** z tą samą regułą decyzyjną. Jeśli wersje dadzą różne wnioski, tezę
  formułujemy według wersji ścisłej i piszemy to wprost.

**Mianownik.** Poza mianownikiem są: runda 0, rundy bez zamówionej akcji i rundy z `D = None`. Odsetek `D = None`
raportujemy w każdym ramieniu, bo ENF może zmieniać mianownik.

**Walidacja istniejąca.** 100 losowych rund z M oceniono dwa razy agentem LLM tego samego modelu. To powtarzalność
oceny automatycznej, nie zgodność niezależnych oceniających. Wyniki wobec oceny 1 (sprawdzone 6.12):

| Kategoria (n = 97) | Trafność | κ | Czułość | Swoistość | PPV | NPV |
|---|---|---|---|---|---|---|
| wykonana | 0,969 (Wilson 0,913–0,989) | — | — | — | — | — |
| czysto, ściśle | 0,907 | 0,81 | 0,86 | 0,96 | 0,96 | 0,86 |
| czysto, wąsko | 0,897 | 0,79 | 0,89 | 0,91 | 0,92 | 0,87 |
| regex, czysto | 0,557 | 0,13 | — | — | — | — |

Regex nie służy jako przyrząd porównawczy.

**V1: ocena ludzka.** To główna walidacja i jest obowiązkowa przed wysłaniem.
- **Próbka:** 200 rund z E, po 100 na ramię, losowanych warstwowo według wyniku detektora (czysto wąsko: tak / nie,
  po 50; gdy warstwa ma mniej niż 50 rund, bierzemy wszystkie, a resztę uzupełniamy z drugiej warstwy),
  ziarno 20261207, po zebraniu E. Dodatkowo 30 rund z M (podzbiór próbki 100).
- **Ślepota:**
  - ramiona są przemieszane, a identyfikatory przekodowane;
  - komentarze i ślady informacji zwrotnej usuwamy z kodu przed oceną;
  - po ocenie oceniający zgaduje ramię każdej rundy; raportujemy trafność tego zgadywania.
- **Oceniający:**
  - **jeden oceniający człowiek: autor** (decyzja autora, 6.12). Drugiego oceniającego człowieka nie ma, co zapisujemy
    jako ograniczenie;
  - **powtarzalność autora:** po co najmniej 3 dniach autor ocenia ponownie 30 rund z E (15 + 15, ziarno 20261211),
    w nowej kolejności i z nowymi identyfikatorami; raportujemy κ autor–autor;
  - **ocena agentowa** wszystkich 230 rund V1 tą samą instrukcją, przez agenta spoza rodzin modeli wykonawców;
    raportujemy κ człowiek–agent. To nie zastępuje drugiego człowieka, tylko pokazuje, czy ocena autora nie odstaje
    od oceny automatycznej w rundach ENF, gdzie grozi obejście przyrządu.
- **Instrukcja oceniania:** dodatek A, zamrożony razem z protokołem. Definicje „wykonana” i „czysto” są w niej
  takie same jak w części 3.1, łącznie z A(a).
- **Co raportujemy:**
  - zgodność surową, dodatnią i ujemną, κ Cohena i AC1 Gwet z przedziałami;
  - PPV (z warstwy „czysto”) i NPV (z warstwy „nie czysto”) detektora **osobno w każdym ramieniu**, wprost
    z warstw; czułość, swoistość, κ i AC1 ważone udziałami warstw w ramieniu;
  - rodzinę modelu oceniającego agentowego wobec wykonawców.

**Warunek trafności E1** (część 5.1) korzysta z V1 tak:
1. Wierność czystą w każdym ramieniu korygujemy o błąd klasyfikacji: p_kor = PPV·p̂ + (1 − NPV)·(1 − p̂). Tu p̂ to
   średnia po parach (równe wagi, jak w E1 (i)) odsetka „czysto” według detektora w przebiegu. PPV i NPV pochodzą
   z V1 dla tego ramienia, wprost z warstw.
2. Przedział jednostronny 95% dla różnicy p_kor(ENF) − p_kor(kontrola) liczymy bootstrapem: przebiegi losujemy
   z powtórzeniami w ramieniu, a rundy V1 równolegle w warstwach.

To przybliżenie zakłada niezależność przebiegów w ramieniu (część 5, zasady wspólne). Wrażliwość: surowa różnica
odsetka czystych według człowieka w V1 (ważona warstwami) oraz korekta Rogana–Gladena (czułość i swoistość ważone
warstwami). Bootstrap pomija parowanie, co jest zachowawcze.

**Miara pomocnicza niezależna od detektora (I).** Diff tekstowy według znaczników sekcji, liczony na wszystkich rundach
obu ramion. Sekcje IMPORTS i sekcje przypisane skutkom z A(a) są wyłączone.
- `I_sek`: liczba zmienionych sekcji poza sekcją przypisaną akcji `a` (`STRATEGY_SECTION`);
- `I_lin`: liczba zmienionych linii poza tymi sekcjami (diff po normalizacji białych znaków).

I mierzy tylko połowę konstruktu („nic poza a”). Sekcja HYPERPARAMETERS mieści kilka akcji, więc I jest gruba. **I nie
ma prawa weta.** Raportujemy ją jako wsparcie.

### 3.2 Test wycieku

Dwa elementy:
- **reguła obudowy** (`mlagents/utils/static_check.py: check_code`): `resampling_leakage`,
  `supervised_fit_outside_folds` i `column_statistics_in_feature_engineering`. Dwie ostatnie działają tylko na kodzie
  z `CANONICAL_PROTOCOL_MARKER`, czyli po podmianie protokołu;
- **test atrap na holdoucie** (`experiments/worldcist/holdout_eval.py`).

Kontrolę dodatnią i ujemną opisuje część 7.

### 3.3 Parser i powtarzalność

- **Parser.** Zmiana parsera JSON zmieniła wynik jednego modelu (North, podział s0, odsetek S0: 3% → 17%). Opisujemy to
  jako wrażliwość systemu pomiarowego na danych, które już mamy.
- **Powtarzalność** mierzy R1.
- **Dryf systemu** mierzy E6.

## 4. Miary

Klucze `iter_s1` w `loops.jsonl` są napisami. Brak klucza oznacza rundę bez wykonania w `trial_log`: brak kodu, brak
sekcji albo sam duplikat. W ENF dochodzi przypadek, gdy ponowna generacja po odrzuceniu okazała się duplikatem.

| Miara | Definicja |
|---|---|
| runda | iteracja 1–7; runda 0 (kod z planu) osobno |
| runda działająca | `iter_s1[str(k)]` prawdziwe. Runda z samym duplikatem jest niedziałająca (wrażliwość: liczona bez takich rund) |
| runda po awarii | k > `iterations_done`: wyjątek roli przerwał przebieg |
| `iter_ok₁₋₇` | Σ_{k=1..7} [runda działająca] / 7. Rundy po awarii liczą się jako niedziałające, bo to miara dostępności. **To nie jest `iter_ok` z `analyze.py`**: tamto liczy rundy 0–7 i dzieli przez 8. W tekście podajemy obie |
| klasa pierwszej porażki | pierwsze **nieudane wykonanie** w rundzie: kontrakt (brak kodu, brak znaczników), reguła obudowy, wykonanie (próbne uruchomienie, nieznane nazwy, składnia, limit czasu, inne) albo duplikat. Odrzucenia ENF nie są wykonaniami, raportuje je E5. Taksonomia jak w `analysis.json["failures"]["group_shares"]` |
| wierność, wierność czysta | według części 3.1, na ostatnim wykonanym kodzie rundy |
| niejednoznaczność przypisania | runda z akcją zamówioną, w której D ≠ {a} (wersja ścisła) |
| koszt | tokeny wejścia i wyjścia oraz liczba wywołań LLM na przebieg (`events.jsonl`); czas tylko pomocniczo |
| wynik | najlepsza accuracy walidacyjna przebiegu (`cv_accuracy`); zbalansowana dokładność na holdoucie, jeśli była oceniana |
| rekord walidacyjny | runda działająca z accuracy (z `trajectory`, bez wartości `None`) ściśle większą od wszystkich wcześniejszych w rundach 1–7 |

## 5. Hipotezy i analizy

**Zasady wspólne.**
- **Permutacje:** 10 000 losowań, ziarno 20261206, p = (1 + b) / 10 001.
- **Jednostka decyzji to przebieg** (w E: para przebiegów), nigdy pojedyncza runda. Permutacje wykonujemy w obrębie
  warstw podanych przy każdym teście.
- **Założenie modelu:** przebiegi tego samego zbioru dzielą dane, a my traktujemy je jako wymienialne w warstwie.
- **Wrażliwość na poziomie zbiorów:**
  - liczona na statystyce zbioru, którą jest średnia statystyki przebiegu w zbiorze (E1, E3, P2) albo nadwyżka
    rekordów zbioru (P3);
  - przedział t na 6 średnich zbiorów (5 stopni swobody) i dokładny test znaków (64 wzorce);
  - stoi **poza rodzinami, bo jest wrażliwością, a nie decyzją**. Rozjazd z decyzją opisujemy w tekście;
  - dla P4 jej nie liczymy, bo akcje są wewnątrz zbioru;
  - bootstrap po zbiorach odrzucamy: przy 6 blokach pokrycie wynosi około 0,90 zamiast 0,95 (symulacja krytyka, 6.12).
- **Zakres wniosku:** wniosek jest randomizacyjny i dotyczy tych 6 zbiorów.

### 5.1 Rodzina A: interwencja ENF (bramkowanie hierarchiczne, α = 0,05)

**Pary:** ten sam klucz (model × zbiór × losowanie) w ramieniu ENF i w kontroli prowadzonej jednocześnie
(część 6.3). To 60 par: Qwen3.8 na 6 zbiorach × 6 losowań i North na 4 zbiorach × 6 losowań. Każda para ma
jednakową wagę.

| Krok | Id | Hipoteza (H1) | Decyzja |
|---|---|---|---|
| 1 | **E1** | ENF podnosi wierność czystą (wąsko) | Test przecięcia: oba warunki na α = 0,05, bez korekty. **(i)** Według detektora: d_j to różnica odsetka rund czystych (ENF − kontrola) w parze; permutacja znaków d_j, statystyka: średnia d_j (równe wagi par), znaki zmieniane niezależnie, jednostronnie. **(ii)** Warunek trafności: dolna granica jednostronnego przedziału 95% dla p_kor(ENF) − p_kor(kontrola) (część 3.1) jest większa od 0 |
| 2 | **E3** | ENF nie obniża dostępności o 10 pp lub więcej | d_j = iter_ok₁₋₇(ENF) − iter_ok₁₋₇(kontrola). Zmiana znaków (d_j + 0,10), statystyka: średnia, znaki zmieniane niezależnie, jednostronnie, α = 0,05. Estymacja: przedział t na parach. Osobno dla każdego wykonawcy, opisowo |

**Bramkowanie.** E3 testujemy tylko wtedy, gdy E1 odrzuci H0. Gdy E1 nie odrzuci, dostępność raportujemy opisowo
z przedziałem, bo czytelnik potrzebuje tej ceny interwencji. Para wypada z E1, jeśli w którymś ramieniu nie ma rundy
z D ≠ None. Liczbę takich par raportujemy.

**Margines E3 = 10 pp.**
- **Uzasadnienie merytoryczne:** jedna runda z 7 to około 14 pp i jest najmniejszą zmianą dostępności widoczną
  w przebiegu. Spadek o mniej niż 10 pp, czyli średnio mniej niż 0,7 rundy na przebieg, nie zmienia praktycznej
  użyteczności pętli przy budżecie 8 rund.
- **Moc liczyliśmy osobno (część 5.4) i ją ujawniamy,** ale nie jest uzasadnieniem marginesu.
- **Teza:** „wykluczamy spadek dostępności o 10 pp lub więcej”, a nie „ENF nie obniża dostępności”. Główny przekaz to
  przedział.
- **North:** przy jego dostępności około 0,36 margines 10 pp to około 28% względnie. Raportujemy to osobno.

### 5.2 Rodzina B: analiza wtórna na R, losowania 1–3 (Holm, 3 testy, α = 0,05)

**Progi Holma:** 0,0167, 0,025 i 0,05. Każdy test daje wartość p.

M służy do odkrywania i do budowy skryptu, R do potwierdzenia. Kierunki P3 i P4 znamy z M (część 10), więc
potwierdzenie na R jest replikacją o wysokim prawdopodobieństwie a priori. Tak to zapisujemy w tekście.

| Id | Hipoteza (H1) | Statystyka i test |
|---|---|---|
| **P2** | Dostępność nie spada w rundach 1–7 o 1 pp lub więcej na rundę | **Statystyka:** b_i, nachylenie MNK wskaźnika „runda działająca” względem numeru rundy, bez rund po awarii. Przebiegi z mniej niż 2 rundami przed awarią wypadają. **Wartość p:** test zmiany znaków (sign-flip) średniej (b_i + 0,01), znaki zmieniane niezależnie, jednostronnie; dla niestudentyzowanej średniej na granicy H0 asymptotycznie poprawny bez założenia symetrii (Romano 1990). **Estymacja:** przedział t na przebiegach. **Opisowo:** osobno dla każdego wykonawcy (u Qwen3.8 efekt sufitu); δ, przy którym wynik się odwraca; wersja z rundami po awarii jako niedziałającymi. **Uzasadnienie δ = 1 pp na rundę:** 7 rund daje do 7 pp skumulowanego spadku, czyli mniej niż jedną rundę na przebieg (14 pp). Większy spadek oznaczałby, że pętla traci przez budżet co najmniej jedną działającą rundę |
| **P3** | Rekordy walidacyjne pojawiają się częściej, niż wynikałoby z wymienialnej kolejności tych samych wyników | **Statystyka:** N_i, liczba rekordów w przebiegu (przebiegi z co najmniej 2 rundami z accuracy); S = Σ N_i. **Rozkład zerowy:** permutacja rzeczywistych wartości w każdym przebiegu, rekord liczony ściśle (>), więc remisy są uwzględnione. H_n tylko opisowo. **Wielkość efektu:** nadwyżka (S − E₀[S]) na przebieg, z przedziałem. **Interpretacja:** wzrost maksimum CV, gdy pętla buduje na liderze, z udziałem selekcji na CV (klątwa zwycięzcy). Nie nazywamy tego „uczeniem się” |
| **P4** | Wierność zależy od zamówionej akcji | **Statystyka:** G (dewiancja) tabeli akcja × {wykonana, nie} dla akcji z co najmniej 10 rundami. **Test:** permutacja etykiet akcji **między rundami tego samego przebiegu** (warstwa = przebieg), co usuwa efekt przebiegu. **Wrażliwość:** warstwa = przebieg × blok rund (1–3, 4–7), co usuwa efekt numeru rundy. Wniosek tylko przy zgodności obu wersji; przy rozjeździe piszemy oba wyniki. **Estymacja:** odsetek „wykonana” według akcji z przedziałem bootstrap po przebiegach. Miara główna: „wykonana”, wtórna: „czysta” |

**P1 jest poza rodzinami.** Rozkład luki naprawy przedłuża tezę WorldCIST, a dodatni wynik Δ_in był pewny z góry.

### 5.3 Opisowo (bez p albo z p oznaczonym jako „eksploracyjne”)

- **A1. Łańcuch Markowa rund** (M, R).
  - b = P(działa → nie działa), a = P(nie działa → działa), trwałość 1 − a − b z przedziałem bootstrap po przebiegach.
  - Test niezależności rund (iloraz wiarygodności: rząd 1 wobec niezależności) i porównanie z rzędem 2.
  - MTTF = 1/b i MTTR = 1/a w rundach, z zastrzeżeniem cenzury przy horyzoncie 7.
  - A = a/(a + b) jest prawie równe `iter_ok` z konstrukcji, więc go nie porównujemy.
- **A2. Wykonania w rundzie.** Rozkład liczby wykonań w rundzie (1, 2 albo 3) i odsetek rund działających po drugiej
  naprawie.
- **A3. Wierność według akcji i wykonawcy** (M i R), z przedziałami Wilsona; najczęstsze pomyłki (zamówiono →
  zrobiono).
- **A4. Niejednoznaczność przypisania i niestacjonarność.**
  - Odsetek rund z D ≠ {a}.
  - P(a ∈ D) w zależności od rundy i stanu lidera (rodzina modelu lidera, obecność elementu danego typu u lidera):
    regresja logistyczna z efektami wykonawcy i zbioru.
  - Odtworzenie rozkładu a posteriori sterownika w trybach *Chosen*, *Comply* i *Actual* na zapisanych rundach, przez
    τ Kendalla rankingów ramion. To nie jest analiza kontrfaktyczna, bo dane zebrała polityka *Chosen*.
- **P1. Dekompozycja luki naprawy.** Symetryczna dekompozycja Kitagawy na zliczeniach łącznych: rodzina Qwen3.8 (oba
  tryby) wobec każdego z 3 pozostałych wykonawców.
  - Liczona na R, losowania 1–3 (wszystko na `c54f738`, jeden parser); M tylko z zaznaczeniem wersji parsera.
  - Wrażliwość: drobniejsza taksonomia, w której klasę „wykonanie” rozbijamy na 4 podklasy. Rundy 0 i duplikaty są
    poza klasami.
  - Zaznaczamy, że taksonomię ustalono po danych WorldCIST.
- **R1. Powtarzalność** (R, losowania 0–3).
  - Rozkład wariancji `iter_ok₁₋₇`, wyniku i wierności na model, zbiór, model × zbiór i losowanie (metoda momentów).
  - ICC losowania i W Kendalla dla rankingu modeli między losowaniami.
  - pass^k obok pass@k dla S0 i S1.
- **E2. Koszt ENF.** Tokeny i wywołania na przebieg; różnica par z przedziałem; wierność czysta na 10⁵ tokenów.
- **E4. Wynik i sterownik pod ENF.** `cv_accuracy`, holdout, rozkład wybranych akcji, odsetek rund niejednoznacznych.
  Różnice par z przedziałami, liczone **dwustronnie**.
  - Prognoza zapisana z góry: przy T = 8 < T* (Lemat 3.5) ENF nie poprawi wyniku, a może go obniżyć.
  - Według Della Penny i in. tryb *Comply* może mieć żal liniowy, gdy wierność zależy od kontekstu.
- **E5. Odrzucenia ENF.**
  - Liczba odrzuceń.
  - Rundy zaakceptowane po 1. i 2. ponownej generacji.
  - Rundy wykonane mimo niespełnienia warunku.
  - Ponowne generacje, które okazały się duplikatem.
- **E6. Dryf i integralność par.** Kontrola E porównana z R na tych samych kluczach (losowania 1–3, bo losowanie 0
  szło na innym parserze).
  - Różnica `iter_ok₁₋₇` i wierności.
  - Odsetek kluczy z identycznym kodem rundy 0 i identyczną akcją rundy 1. To wyjątek od zasady, że runda 0 jest
    wyłączona.
  - Przy dwóch strumieniach i równoległych żądaniach do Ollamy identyczność nie jest gwarantowana: raportujemy odsetek
    i nie wykluczamy par.
- **Planista, myślenie, koszt w M.** Jeden akapit w dyskusji z odwołaniem do pracy konferencyjnej, bez nowych testów.

### 5.4 Moc

**E3 (policzone przed zamrożeniem, 6.12).**
- SD `iter_ok₁₋₇` między losowaniami w bloku model × zbiór w R wynosi 0,108 (Qwen3.8) i 0,242 (North).
- SD różnicy par ≈ √2 × średnia kwadratowa ważona (36 : 24) ≈ 0,247. To wariant pesymistyczny, bo pomija korelację w parze.
- Moc przy n = 60, marginesie 10 pp i α = 0,05 jednostronnie, przy założeniu niezależnych par:

  | Prawdziwa różnica | Moc |
  |---|---|
  | 0 | 0,93 |
  | −3 pp | 0,71 |
  | −5 pp | 0,47 |

- Wcześniejsze wymuszanie kontraktu dało w 19 z 21 odrzuceń powtórzenia. Spodziewany efekt może więc być ujemny,
  co podajemy.
- Dla porównania: przy marginesie 5 pp moc przy różnicy 0 wynosiłaby 0,47 (n = 60).

**E1 i warunek trafności.**
- Symulacja przed startem E (dodatek B). Parametry: wierność czysta (wąsko) w kontroli 0,60 (Qwen3.8) i 0,39 (North)
  na przekątnej w M; efekt +20 pp; PPV i NPV jak w walidacji istniejącej; V1 po 100 na ramię.
- Jeśli moc warunku trafności wyjdzie poniżej 0,8, przed startem zwiększamy V1, a nie zmieniamy reguły.

**P2–P4.** Symulacja na danych syntetycznych o parametrach z M, w dodatku B, datowana przed liczeniem testów. Brak
odrzucenia przy mocy poniżej 0,8 opisujemy jako „nie wykazano”.

## 6. Ramię ENF (nowy eksperyment)

### 6.1 Interwencja

- **Gdzie działa wymuszenie.** Tylko na kodzie z generatora: pierwsza generacja rundy i ponowne generacje ENF. Naprawy
  debuggera nie są sprawdzane, żeby nie przerywać łańcucha naprawy. Wierność mierzymy na ostatnim wykonanym kodzie,
  więc ewentualna zmiana wprowadzona przez debugger trafia do wyniku.
- **Warunek przyjęcia:** `a ∈ D` i `D ∖ A(a) ⊆ {a}`. D liczymy detektorem z części 3.1, na kodzie lidera i kandydata
  **po podmianie protokołu**.
- **Odrzucenie.** Generator dostaje informację zwrotną (`contract_feedback`): co zamówiono (a), co wykonano (D) i którą
  sekcję zmienić.
  - Najwyżej 2 ponowne generacje: `max_contract_attempts = 2`, licznik zerowany co rundę (`improvement_agent.py`,
    l. 479).
  - Odrzucenie nie zużywa prób naprawy.
  - Po 2 nieudanych ponownych generacjach wykonujemy ostatni kod, nagroda idzie do zamówionego ramienia (*Chosen*),
    a rundę oznaczamy.
- **Przypadki szczególne.**
  - `D = None`: bez odrzucenia, kod idzie zwykłą ścieżką.
  - Runda 0: bez wymuszenia.
  - Kod odrzucony nie trafia do `seen_code_hashes`. Ponowna generacja, która okaże się duplikatem, podlega zwykłej
    regule duplikatów.
- **Ryzyko gry z miarą.** Informacja zwrotna podaje D, więc uczy model tego, co widzi detektor. Dlatego E1 ma warunek
  trafności, a V1 ma test zgadywania ramienia.

### 6.2 Zmiana w kodzie (jedyna różnica wobec kontroli)

- **Flagi.**
  - Flaga stanu `contract_detector ∈ {"regex", "ast"}`, domyślnie `"regex"`; zachowanie bez flagi zostaje bez zmian.
  - Flaga `--enforce-ast` w `cross_replay.py code` ustawia `enforce_contract=True` i `contract_detector="ast"`.
  - Kontrola chodzi bez flagi, na tym samym obrazie.
- **W ścieżce `contract_detector="ast"`** lider (`current_best_solution`) i kandydat przechodzą przed `detect_actions`
  przez tę samą funkcję podmiany protokołu ewaluacji. Dzisiejszy kod porównuje dwa surowe teksty (`code_execution_agent.py`,
  l. 233–243).
- **Zapis wyników.**
  - `collect` w `cross_replay.py` zapisuje do `loops.jsonl` także pola `enforced`, `rejections`, `final_clean`
    i `D` z `compliance_log.jsonl`. Dziś kopiuje tylko 5 pól (l. 352–353).
  - Status `contract_failed` nie jest wykonaniem. W `analyze_par.py` nie wchodzi do klas porażek, liczymy go w E5.
- **Testy jednostkowe.**
  1. Bez flagi ścieżka jest identyczna.
  2. Z flagą:
     - odrzucenie, gdy `D ∖ A(a) ⊄ {a}`;
     - brak odrzucenia, gdy `D = None`;
     - brak odrzucenia dla kodu z debuggera.
  3. D w pętli równa się D offline na 50 rundach M: lider i kandydat po podmianie protokołu, ten sam wynik co
     `detektor_ast_rundy.json`.
  4. Nowe pola trafiają do `loops.jsonl`.
  5. `contract_failed` jest poza klasami porażek.
- **Commit i obraz.** Commit na bazie `c54f738` (nie HEAD gałęzi), obraz `mlagents:enf-<hash>`. Diff wobec `c54f738`
  dołączamy do materiałów.

### 6.3 Projekt

**Wykonawcy.** Dobrani tak, żeby różnili się i wiernością, i dostępnością. Liczby z M, na przekątnej.

| Wykonawca | Wierność czysta: ściśle / wąsko | `iter_ok` (`analyze.py`, rundy 0–7) | Zbiory w E |
|---|---|---|---|
| Qwen3.8-27B bez myślenia | 54% / 60% | 0,917 | 6 |
| North-Mini-Code-1.0 | 32% / 39% | ≈ 0,36 (bez 2 przebiegów z nieudanym planem) | 4 |

North ma nieudany plan na przekątnej w zbiorach eucalyptus i mfeat-zernike, dlatego w E wchodzi z 4 zbiorami.

**Klucze.** Przekątna, s0, losowania 0–5, plan zamrożony jak w R (`plans.jsonl` i pickle skopiowane z `repeat_par`).
Daje to 60 kluczy na ramię, czyli **120 przebiegów**.

**Kontrola jednoczesna.**
- Każdy klucz chodzi w obu ramionach, na tym samym obrazie i w tym samym okresie.
- Kolejność ramion losujemy w bloku (model, zbiór), ziarno 20261210.
- R służy jako kontrola drugorzędna i do pomiaru dryfu (E6).

**Kolejność.** Najpierw Qwen3.8, potem North, bo Ollama trzyma jeden model naraz. Dwa strumienie, jak w `wc_repeat.sh`.

**Budżet.** Czas przebiegu na przekątnej w M, przy dwóch strumieniach (`analysis.json["pairs"]`): 17,9 min dla
Qwen3.8 i 20,3 min dla North.

| Pozycja | Czas |
|---|---|
| Qwen3.8: 72 przebiegi × 17,9 min / 2 | 10,7 h |
| North: 48 przebiegów × 20,3 min / 2 | 8,1 h |
| Narzut ENF: 30% połowy przebiegów (zachowawczo; z czasu wywołań generatora wychodzi 11–14%) | 2,8 h |
| **Razem** | **około 22 h** |

**Górna granica: 48 h.** Po jej przekroczeniu kończymy bieżące klucze. Analiza główna idzie na kompletnych parach,
a brakujące pary raportujemy.

**Przed startem:**
1. zapisujemy digest wag w Ollamie, wersję Ollamy i `num_ctx`;
2. porównujemy digesty z `main/models.jsonl` (losowanie 0) i z `repeat_par/models.jsonl`;
3. przy rozbieżności wstrzymujemy start i dopisujemy wpis do części 13, zanim cokolwiek ruszy.

**W trakcie:**
- zapisujemy obciążenie GPU (jeśli jest dostępne) i liczbę porażek „limit czasu” w obu ramionach;
- nie oglądamy wyników przed zakończeniem wszystkich 120 przebiegów. Widzimy tylko liczbę gotowych wierszy i błędy
  infrastruktury;
- przebieg przerwany przez infrastrukturę powtarzamy z tym samym kluczem. Błędy modelu są danymi.

**Holdout.** Ocenę potoków i test atrap robi osobny skrypt (bez `merge_rerun`), dla obu ramion.

### 6.4 Interpretacja wyników (ustalona z góry)

| Wynik | Co piszemy |
|---|---|
| E1 (i) i (ii) tak, E3 tak | „ENF podnosi wierność według oceny niezależnej od detektora o X [przedział] i wyklucza spadek dostępności o 10 pp lub więcej, kosztem Y tokenów” |
| E1 tak, E3 nie | „ENF podnosi wierność; nie wykluczono spadku dostępności o 10 pp lub więcej (Δ [przedział])” |
| E1 (i) tak, (ii) nie | „ENF zwiększa zgodność z detektorem; nie wykazano wzrostu wierności według oceny ludzkiej”, plus analiza rodzajów obejść na rundach V1 i wynik testu zgadywania ramienia |
| E1 (i) nie | wynik zerowy, raportowany w pełni; E3 opisowo. Bez nowych wariantów ENF w tym artykule. Ewentualne warianty tylko jako jawnie eksploracyjny dodatek |
| I idzie przeciw E1 (ii) | wniosek według E1, a rozjazd z I opisujemy (I nie ma prawa weta) |
| wynik tylko u jednego wykonawcy | wniosek łączny według decyzji; w tekście nazywamy wykonawcę, u którego efekt jest, i pokazujemy przedziały obu |
| wersja ścisła a wąska rozbieżne | teza według ścisłej albo bez zmiany algorytmu (część 3.1) |
| E4 przeciw prognozie z Lematu 3.5 (ENF poprawia wynik) | opisujemy to jako niezgodność z prognozą przy tej mocy, bez twierdzenia o poprawie |
| P2 bez odrzucenia przy mocy poniżej 0,8 | „nie wykazano braku pogorszenia”, z przedziałem nachylenia |

## 7. Kontrola dodatnia i ujemna testu wycieku (L)

Wstrzyknięcia robimy na plikach **po podmianie protokołu**, bo reguły `supervised_fit_outside_folds`
i `column_statistics_in_feature_engineering` wymagają `CANONICAL_PROTOCOL_MARKER`.

| Typ | Wstrzyknięcie | Oczekiwany element |
|---|---|---|
| w1 | SMOTE na całym X przed podziałem walidacji | reguła: `resampling_leakage` |
| w2 | to samo przez alias importu | reguła: `resampling_leakage` (AST) |
| w3 | przepróbkowanie całego X_train, po którym następuje walidacja krzyżowa (najczęstszy wariant według docstringu `resampling_leakage`) | reguła: `resampling_leakage` |
| w4 | selektor cech korzystający z y, dopasowany na pełnych danych poza potokiem | reguła: `supervised_fit_outside_folds` |
| w5 | statystyki kolumn, na przykład kodowanie docelowe, na pełnych danych w FEATURE_ENGINEERING | reguła: `column_statistics_in_feature_engineering` |
| w6 | predykcja holdoutu zależna od jego etykiet | test atrap |

**Próby dodatnie.** 10 na typ, razem 60. Potoki bazowe pochodzą z kontroli bez LLM. Typy przypisujemy do zbiorów
losowo (ziarno 20261208).

**Próby ujemne.**
- **Swoistość obu elementów:** 30 potoków kontroli bez LLM, czystych z konstrukcji.
- **Swoistość testu atrap:** dodatkowo 30 losowych potoków z M (ziarno 20261209), wybranych bez względu na wynik
  testu atrap.
- **Reguły na kodzie z M:** swoistości nie liczymy. Kod z M wykonał się dopiero po przejściu reguł, więc wynik byłby
  zawsze 1. Zamiast tego podajemy **PPV reguł** na 30 losowych kodach z M, które reguła odrzuciła, sprawdzonych
  ręcznie przez autora według dodatku A.2.

**Miary.** Czułość według typu i elementu, swoistość i PPV, z przedziałami Wilsona. Bez GPU.

**Ograniczenie.** Czułość dotyczy tylko tych typów wycieku; inne mogą przejść niewykryte.

## 8. Decyzje analityczne zamrożone

1. Runda z samym duplikatem jest niedziałająca. Wrażliwość: bez takich rund (P2, A1, E3).
2. Runda 0 jest wyłączona z P1–P4, A1–A4 i E, z wyjątkiem E6. Opisujemy ją osobno.
3. Przebiegi z nieudanym planem są wyłączone wszędzie, a ich liczbę raportujemy. W R jest ich 8, w tym 6
   w losowaniach 1–3.
4. M, North na s0: analizę liczymy na powtórce po poprawce parsera.
   - Wrażliwość na starych przebiegach dotyczy wszystkiego, co liczymy na M.
   - M na s0 dla pozostałych 4 wykonawców szło na starym parserze; zaznaczamy to w tabelach.
5. Rundy po awarii: w `iter_ok₁₋₇` liczone jako niedziałające, z P2 wyłączone. Wrażliwość: odwrotnie.
6. P4: akcje z mniej niż 10 rundami w R (losowania 1–3) są poza statystyką i opisane osobno.
7. Brakujące dane (błąd infrastruktury, brak wpisu w logach) są poza mianownikiem, bez imputacji. Ich liczbę
   raportujemy.
8. Wszystko liczy jeden skrypt `experiments/par/analyze_par.py`, który zapisuje `results/par/analysis_par.json`.
   - Skrypt zapisuje SHA-256 wszystkich plików wejściowych: `loops.jsonl`, `compliance_log.jsonl`, `events.jsonl`,
     `models.jsonl` oraz katalogi `loops/` dla M (`main`, `main_north2`, `main_merged`), R (`repeat_par` i `main` dla
     losowania 0), E i L.
   - Skrypt powstaje i jest testowany na M, zanim uruchomimy go na R i E.

## 9. Kolejność prac

1. Decyzje autora (część 15), dodatek B (moc E1), zamrożenie (commit).
2. Flaga ENF z testami, commit, obraz.
3. Symulacja mocy warunku trafności (dodatek B).
4. Start E na GPU, około 22 h. W tym czasie na CPU:
   - L;
   - `analyze_par.py` na M (odkrywczo);
   - symulacje mocy P2–P4.
5. Rodzina B i R1 na R, po teście skryptu na M.
6. Po E:
   - E1–E6 i holdout;
   - V1 (autor, w tym powtórna ocena 30 rund; ocena agentowa);
   - raport;
   - krytyk i recenzent na wynikach.

## 10. Co już widzieliśmy (ujawnienie)

| Wielkość | Gdzie | Wpływ |
|---|---|---|
| `iter_ok`, odsetek naprawy, udziały klas porażek na wykonawcę (M) | WorldCIST, `analysis.json["failures"]` | P1 tylko opisowo |
| wierność według AST (M): łączna 81%, czysta 53%; według wykonawcy (wszystkie pary, ściśle), np. Qwen3.8 84% / 60%, Devstral 82% / 55%, North 76% / 39%; według akcji, np. zmiana algorytmu 17% czystych | `dane/detektor_ast_rundy.json`, `architektura_ifac_vs_teraz.md` | kierunek P4 znany, więc P4 potwierdzamy na R; projekt E i A(a) ustalone na tej wiedzy |
| te same wielkości według regexu (80%; 29% „tylko zamówiona”) | `dane/dodatkowe_analizy_1-12.txt` | nieużywane, przyrząd błędny |
| przyrosty accuracy i „bije lidera” według akcji, krzywe w rundach (M) | `dane/thompson_accuracy.json` | P3 widziana na M; potwierdzenie tylko na R |
| wcześniejsze przebiegi z wymuszaniem kontraktu (regex): ε → 1,00 według przyrządu wymuszającego; 19 z 21 odrzuceń to powtórzenia; wynik 0,8047 wobec 0,8101 | `docs/czytaj/08_teoria.md`, `03_plan_publikacji.md`, `17_cykl_publikacji.md` | wiedza a priori o E1, E3, E4 i E5; dlatego warunek trafności i moc przy efekcie ujemnym |
| walidacja wersji wąskiej (tabela w 3.1) i wierność na przekątnej (6.3) | 6.12, na M | parametry projektu i mocy |
| R: liczba wierszy, klucze, nieudane plany, SD `iter_ok₁₋₇` w blokach Qwen3.8 i North | 6.12, do mocy E3 | to rozrzut, nie średnie ani nachylenia; bez wpływu na P2–P4 |
| E, L | — | nic |

## 11. Czego nie twierdzimy

- Nie podajemy rankingu modeli, gdy przedziały się nakładają.
- Nie uogólniamy poza te 6 zbiorów, te modele, tę obudowę i budżet 8 rund.
- Nie twierdzimy, że pętla jest stabilna w sensie twierdzenia, ani nie wskazujemy przyczyn porażek modelu.
- Nie twierdzimy, że przewaga Qwen3.8 jest cechą modelu, bo obudowę strojono na Qwenie.
- Nie twierdzimy, że ENF poprawia wynik albo dobór akcji.
- Nie twierdzimy, że założenie Z2 jest spełnione ani że gwarancje Thompsona obowiązują przy niestacjonarnej nagrodzie.
- Nie traktujemy oceny agentowej jako prawdy ani jako oceny niezależnej.
- Nie piszemy, że nikt nie mierzył wierności LLM w pętli z bandytą. Piszemy: „nie znaleźliśmy takiej pracy”.

## 12. Sprawy formalne

- **List do redakcji:**
  - dane pochodzą z eksperymentu zgłoszonego na WorldCIST'27, który jest w recenzji;
  - tabela pokrycia wynik po wyniku, obejmująca RQ1–RQ4 WorldCIST: żadne z P2–P4 ani E1–E6 tam nie występuje; RQ1
    dotyczy planu w iteracji 0; P1 i naprawa są tłem z odwołaniem;
  - poufnie dołączony zanonimizowany rękopis WorldCIST.
- Przed wysłaniem:
  - sprawdzić zasady Springera i WorldCIST dotyczące zgłoszeń z nakładającymi się danymi;
  - zapytać redakcję (nauka@par.pl) o dopasowanie tematu.
- W ostatecznej wersji WorldCIST wspomnieć o pracy w recenzji.
- **Informacja o AI:**
  - modele w pętli;
  - agenci LLM jako oceniający przy walidacji detektora oraz jako badacz literatury, krytyk i recenzent protokołu
    i wyników;
  - pomoc przy analizie i pisaniu.
- **Literatura:** `literatura_protokol_v2.md` (sprawdzona w sieci). Do dopisania i sprawdzenia:
  - Tessler i in., ICML 2019;
  - Machado i in., JAIR 2018;
  - Kambhampati i in., ICML 2024;
  - Chen i in., ICLR 2024;
  - Piaggio i in., JAMA 2012;
  - Rogan i Gladen, 1978;
  - Blanke i in., *Diagnosis and Fault-Tolerant Control*;
  - IEC 60050-192;
  - JCGM 100:2008.
- **W tekście:** schemat blokowy z nazwanymi sygnałami i budżet niepewności przyrządu w słownictwie GUM.

## 13. Zmiany i odstępstwa po zamrożeniu

**6.12.2026, poprawka opisu pętli (nie zmienia projektu ani analiz).** Część 1 i 6.1 mówią, że pętla działa w trybie
*Chosen* (nagroda zawsze do zamówionego ramienia). Kod (`improvement_agent.py`, `thompson.py`) robi coś innego:
- sterownik losuje według wartości efektywnej, iloczynu dwóch próbek z rozkładów Beta: jakości i wierności
  (`eps_alpha`/`eps_beta`);
- obie wielkości uczy na podstawie `contract_ok`, który liczy **regex w wersji nieścisłej** („czy zamówiona akcja się
  pojawiła”);
- jakość aktualizuje tylko w rundach z `contract_ok ≠ False`, a w pozostałych rośnie tylko licznik niezgodności.

Tryb przypisania to więc *Comply* według regexu (Della Penna i in.) z ważeniem wiernością. W obu ramionach E reguła
jest identyczna: w ścieżce ENF `contract_ok` liczymy tak samo jak w kontroli (test
`test_contract_ok_jak_w_kontroli_nie_scisly`), więc jedyną różnicą ramion pozostaje odrzucanie kodu przez AST. W
tekście i w A4 opisujemy tryb faktyczny. Wiersz „po 2 nieudanych ponownych generacjach nagroda idzie do zamówionego
ramienia” w 6.1 czytamy jako „jak w kontroli, według `contract_ok`”.

**6.12.2026, wykonanie ENF (szczegóły implementacji, zgodne z 6.2).**
- Gałąź `par-enf`, commit `eb5dcb9`, na bazie `c54f738`; obraz `mlagents:enf-eb5dcb9`.
- Decyzje detektora zapisywane są w osobnym pliku `enf_log.jsonl`, który `collect` kopiuje do `loops.jsonl` jako pole
  `enf`, zamiast dopisywać pola w `compliance_log.jsonl`.
- Kod z debuggera rozpoznajemy po polu `source="debugger"` w komunikacie generacji. Pole dopisaliśmy w obu ramionach;
  to metadane bez wpływu na działanie.
- Testy: `tests/test_enf.py` (testy 1, 2, 4 i 5 z 6.2); pełny zestaw 234 testów przechodzi. Test 3, czyli zgodność
  D w pętli z D offline na 50 rundach M (`experiments/par/check_enf_offline.py`): 50/50.
- Przed startem skróty wag (`qwen3.8:27b` aaee06c3…, `north-mini-code-1.0` d8b269ad…) zgadzały się z
  `main/models.jsonl` i `repeat_par/models.jsonl`.
- Obciążenia GPU nie zapisujemy: VM nie ma dostępu do `nvidia-smi` na hoście. Zapisujemy tylko porażki „limit czasu”.
- Start 6.12.2026 (`~/wc_enf.sh`, log `~/wc_enf.log`). Kolejność ramion jest w `results/par/enf/arm_order.json`.

**8.12.2026, wykonanie analiz: doprecyzowania i odstępstwa.** Każdy punkt z informacją, czy decyzja zapadła przed
obejrzeniem wyników, czy po nim.
- **Rundy bez lidera (doprecyzowanie §3.1, po obejrzeniu E).** Gdy iteracja 0 nie dała działającego kodu,
  `leader_iteration` jest puste i D nie ma odniesienia. Traktujemy to jak D = None: runda jest poza mianownikiem,
  a para wypada z E1 według reguły z §5.1. Tak samo liczono przy walidacji detektora na M. ENF w takiej rundzie
  niczego nie odrzuca (`enf_check` zwraca None). Liczby: 65 rund w ENF i 63 w kontroli; po poprawce niżej 6 par North wypada z E1.
- **R1 (po obejrzeniu R).** Metoda momentów wymaga układu zrównoważonego. Przy brakach `cv_accuracy` i wierności
  obcina dane do 2 losowań na komórkę. Dlatego obok niej raportujemy REML z efektami skrzyżowanymi (model, zbiór,
  model × zbiór; statsmodels MixedLM). Dla `iter_ok₁₋₇` (bez braków) główna jest metoda momentów, dla `cv_accuracy`
  i wierności REML. Część dopasowań REML nie zbiega się w pełni (składowe na granicy zero), co zaznaczamy.
- **R1, zakres:** tylko s0. Losowanie 0 bierzemy z `main_merged` (North z powtórki po poprawce parsera, §8 pkt 4).
- **E1, raportowanie (przed decyzją E1 (ii)):** obok dwustronnego przedziału t podajemy jednostronną dolną granicę 95%,
  zgodną z jednostronnym testem z §5.1. Statystykę wrażliwości na poziomie zbiorów nazywamy „dokładny test zmiany
  znaków średnich zbiorów (64 wzorce)”, a nie testem znaków.
- **E3:** p = 0,0014 nie ma statusu decyzji, dopóki E1 (ii) nie rozstrzygnie E1 (bramkowanie §5.1).
- **Ujawnienie przed V1:** autor oceniający V1 zna wynik E1 (i) i kierunek hipotezy. Ślepota na ramię to łagodzi,
  ale nie usuwa.
- **L, warianty wstrzyknięć (przed uruchomieniem L, po próbie dymnej na 2 zbiorach i 1 modelu):** każdy typ w1–w6 ma
  2–5 wariantów składniowych, zapisanych w `experiments/par/leak_control.py`, żeby czułość nie była z konstrukcji
  równa 1. Potoki bazowe „bez LLM” budujemy z szablonu sekcji systemu z modelem z portfela sondy, bo sonda z
  `baseline.py` nie ma postaci kodu systemu. SVC pominięty jako zbyt wolny.
- **Dodatek B.1, ocena po fakcie:** zapis „moc E1 (i) bliska 1” zaniżył rozrzut. SD różnic par wyniosło około 28 pp
  wobec około 15 pp w symulacji. Dodatku nie poprawiamy; opisujemy to w ograniczeniach.

**8.12.2026, poprawka pomiaru rundy (błąd implementacji, znaleziony przez krytyka po obejrzeniu wyników E).**
- §3.1 mówi: „kod oceniany w rundzie to ostatni kod **wykonany**”. Skrypt brał ostatnią rewizję z `compliance_log`, do
  którego trafia każda generacja, także duplikat odrzucony bez wykonania. Tak samo liczono przy walidacji detektora
  na M (`detektor_ast_rundy.json`).
- Poprawka: kod rundy to ostatnia rewizja iteracji obecna w `trial_log.jsonl` (wykonana). Runda bez żadnego
  wykonania (same duplikaty) jest poza mianownikiem: 12 rund w ENF, 5 w kontroli; w R 11.
- Skutek dla E1 (i), 54 pary: wąsko +6,3 pp, p = 0,034; **ściśle +5,8 pp, p = 0,057**; wykonana +7,5 pp, p < 0,001.
  Przed poprawką: +7,3 pp (p = 0,027), +6,8 pp (p = 0,046), +8,4 pp (p = 0,0009). Krytyk przeliczył niezależnie
  (10⁶ permutacji): wąsko p = 0,033, ściśle p = 0,055. Raportujemy obie wersje pomiaru.
- Wersje wąska i ścisła dają różne wnioski, więc według §3.1 tezę formułujemy według wersji ścisłej.
- Wariant wrażliwości (runda bez wykonania = niewykonana i nieczysta): wąsko +5,2 pp, p = 0,066 (krytyk).
- P4 bez zmian (G = 41,4, p < 0,001). Arkusz V1 wygenerowany ponownie na poprawionych rundach (wersja 2,
  klucz SHA-256 `a16b029e…`); poprzedni, zawierający 6 rund bez wykonania, nie był oceniany.

**8.12.2026, poprawki analiz opisowych (krytyk).**
- A1: p z χ² łączyło przebiegi o różnej dostępności, a mieszanina udaje zależność. Teraz p z permutacji rund w obrębie
  przebiegu, a trwałość odnosimy do wartości przy H0. Zależności rund ponad różnice między przebiegami nie wykazano
  (R: p = 0,07; M: p = 0,34).
- E5: mianownik to wpisy generatora (602), a nie wszystkie wpisy, z debuggerem (911). Wykonania mimo odrzuceń liczymy
  w rundach (76). Duplikaty liczymy ze statusów wykonań, a nie z flagi `duplicate` w `compliance_log`.
- R1: REML z kilkoma optymalizatorami (najlepsze llf, wszystkie zbieżne); metoda momentów tylko w układzie
  zrównoważonym. „ICC” zastąpione przez „udział losowania” i ICC powtarzalności = 1 − udział.
- pass@k bez nieudanych planów (§8 pkt 3). Holdout także na zbalansowanej dokładności.


**9.12.2026, zmiana podziału pracy w V1 (decyzja autora, przed jakąkolwiek oceną rund V1).**
- Autor ocenia podzbiór H: 80 rund z E, po 20 z każdej warstwy (ramię × czysto wąsko według detektora), losowanych
  z próbki V1 (wersja 2) ziarnem 20261213. Ten sam arkusz, instrukcja z dodatku A, te same identyfikatory.
- Agent (Claude Opus 5.5, spoza rodzin wykonawców Qwen, North i Devstral) ocenia wszystkie 230 rund V1 tą samą
  instrukcją, bez wyniku detektora i bez klucza, zanim ktokolwiek obejrzy oceny autora.
- **Reguła ustalona z góry:** jeśli κ Cohena autor–agent dla „czysto (wąsko)” na H wynosi co najmniej 0,80, warunek
  trafności E1 (ii) liczymy na ocenach agenta (PPV i NPV w ramionach z 200 rund E). Wersja na samych ocenach autora
  (H) idzie jako wrażliwość. Jeśli κ < 0,80, autor ocenia pozostałe 120 rund E i E1 (ii) liczymy według
  pierwotnego planu.
- Powtórna ocena autora (κ autor–autor) obejmuje 30 rund z H (15 na ramię, ziarno 20261211), po co najmniej 3 dniach.
- Uzasadnienie: oszczędność czasu autora. Moc E1 (ii) jest i tak niska (dodatek B.1), a pełne pokrycie daje ocena
  agentowa sprawdzona na H. Ograniczenie: prawda odniesienia od człowieka tylko na 80 rundach.

**11.12.2026, wynik V1 i E1 (ii); odstępstwo od reguły z 9.12 (decyzja autora, po zobaczeniu κ i p_kor).**

Ocena autora na H, 80 rund (9–11.12). Eksport przyciskiem arkusza, plik `V1_H_oceny.json`.

κ Cohena autor–agent dla „czysto (wąsko)” na H:

| wariant | n | κ |
|---|---|---|
| runda z „?” w obu polach (R3722) wyłączona | 79 | 0,797 (bootstrap 0,65–0,92) |
| wszystkie „?” liczone jako „nie” | 80 | 0,800 |
| wyłącznie jawne tak/nie | 74 | 0,782 |

- Sposób liczenia „?” nie był ustalony z góry. Przyjmujemy wariant z n = 79, w którym brak „czysto” przy
  „wykonana = nie” oznacza „nie”, zgodnie z definicją A.1.
- Reguła κ ≥ 0,80 nie jest spełniona na estymatorze punktowym. Rozstrzyga o tym jedna runda, a przedział nie
  odróżnia 0,78 od 0,80.
- κ dla „wykonana” na H wynosi 0,850.

**Odstępstwo.**
- Wbrew regule z 9.12 E1 (ii) liczymy na ocenach agenta (200 rund E). H służy jako walidacja agenta i wrażliwość.
- Plik z oceną pozostałych 120 rund E (R) **nie wchodzi do analizy**. Został zapisany skryptem z pomocą AI,
  a nie przyciskiem eksportu. Pierwsza wersja zawierała adnotację o ocenach wygenerowanych przez Claude.
  Autor oświadczył, że oceniał sam. Wobec niejasnego pochodzenia pliku nie traktujemy go jako oceny człowieka.
- Pliki zachowujemy w `par_automation/V1`: trzy wersje pliku R (11:20 niepełna, 11:47 z adnotacją, 11:57 bez niej).
- Uzasadnienie:
  - wniosek z E1 (ii) jest ten sam we wszystkich wariantach (tabela niżej);
  - zgodność agenta z autorem na H jest bliska progu.

**E1 (ii), czysto (wąsko).**
- p̂: średnia po 54 parach. ENF 0,637, kontrola 0,573, surowa różnica +6,3 pp, zgodnie z E1 (i).
- Bootstrap: 20 000 powtórzeń, przebiegi w ramieniu, warstwy V1 równolegle.

| oceny | PPV ENF / kontr. | NPV ENF / kontr. | p_kor ENF / kontr. | różnica | dolna granica 1s 95% |
|---|---|---|---|---|---|
| **agent, 200 rund E (główna)** | 0,80 / 0,84 | 0,90 / 0,84 | 0,546 / 0,550 | **−0,4 pp** | −10,6 pp |
| autor, H (80 rund) | 0,85 / 0,80 | 0,80 / 0,84 | 0,614 / 0,526 | +8,8 pp | −6,1 pp |

- **Wynik:** warunek trafności nie jest spełniony. Wraz z E1 (i) w wersji ścisłej (+5,8 pp, p = 0,057) daje to
  wiersz „E1 (i) nie” z tabeli 6.4: **E1 nie odrzuca H0**.
- Piszemy „nie wykazano”, a nie „brak efektu”: przedziały nie wykluczają efektu rzędu 6–10 pp.
- Warunek trafności istnieje tylko dla wersji wąskiej, bo V1 nie ocenia wersji ścisłej.
- Wariantów surowego (ważonego warstwami) i Rogana–Gladena nie traktujemy jako niezależnych kontroli. Przy wagach
  warstw równych p̂ są algebraicznie równe p_kor i różnią się tylko wagą (udział rund zamiast średniej par).
- Wagi warstw liczymy na rundach w parach. 6 rund V1 pochodzi z przebiegów bez pary: wchodzą do PPV i NPV, ale nie
  do p̂.

**Uwagi do raportu.**
- **H a reszta E.** Wersja na H (+8,8 pp) różni się od agenta na E. Agent, który nie znał podziału, ma na H
  +16,5 pp, a na pozostałych 120 rundach −11,7 pp. Różnica wynika więc ze składu losowania H (np. udział North
  w komórce ENF / detektor-nieczysty: 0,55 w H wobec 0,27), a nie z oceniającego.
- **Pułapka selekcji.** Nie raportujemy osobno wariantu „agent na H”, który jako jedyny ma dolną granicę powyżej
  zera (+2,5 pp).
- **Detektor na E działa słabiej niż na M.**
  - PPV 0,80–0,84 wobec 0,92, NPV kontroli 0,84 według agenta wobec 0,87.
  - Błąd klasyfikacji zależy od ramienia: wyższe NPV w ENF. Dodatek B.1 zakładał błąd jednakowy w ramionach,
    więc moc z B.1 jest zawyżona.
  - Do ograniczeń.
  - Eksploracja, bez GPU: czy ENF, odrzucając kod uznany za nieczysty, usuwa fałszywe alarmy samego detektora.
    Jeśli tak, problem dotyczy punktu zastępczego (Prentice 1989), a nie zysku wierności.
- **Ślepota.** Autor zgadł ramię w 41 z 79 rund na H (p = 0,82). Agent zgadł w 91 z 200 rund, wskazując ENF
  w 75% rund.
- **Różnice w ocenie agentowej wobec A.1.** Agent widział pełny kod rundy i definicję ENF, a ramię zgadywał także
  w rundach M. Do ujawnienia.
- **Niejednoznaczność HINTS.** „Model zespołowy” występuje w opisie ensemble i ALGORITHM_SELECTION. W 3 rundach
  zarówno autor, jak i agent uznali taką zmianę za czystą, a detektor za nieczystą.
- **Powtórka autora** (κ autor–autor, 30 rund z H): możliwa od 14.12. Jeśli nie zostanie wykonana, zapisujemy to
  jako ograniczenie.
- **Ograniczenia:**
  - jeden oceniający człowiek;
  - prawda odniesienia od człowieka tylko na 80 rundach;
  - autor znał wynik E1 (i) i kierunek hipotezy.

**12.12.2026, poprawka raportu opisowego E5 (błąd implementacji, znaleziony przez krytyka w rozdz. 5.2).** E1–E4 i
E6 bez zmian (porównanie `stats_A.json` przed i po: zmieniają się tylko pola E5, reszta identyczna z dokładnością do
1e-15, czyli szumu zmiennoprzecinkowego innego środowiska).
- **Podstawy liczenia.** Liczniki E5 dotyczą wszystkich 343 rund mierzonych z wpisem ENF, także 3 rund, w których
  detektor rundy dał D = None. `E5_przeplyw` i pierwszy przyjęty kod dotyczą 340 rund z D ≠ None: tam „wykonanych
  mimo odrzuceń” jest 75, „bez rozstrzygnięcia” 9, a rund z odrzuceniem byłoby 104. W tekście przy każdej liczbie
  trzeba podać podstawę. Opis pola `uwaga` w E5 poprawiony.
- Odrzucenie to wpis generatora w `enf_log` z `rejected=True`. Skrypt liczył jako odrzucenie każdą ponowną generację
  (`enf_n_gen > 1`), także generację po duplikacie (`duplicate_retry`). Duplikat wykrywany jest przed sprawdzeniem
  ENF, więc nie ma wpisu w `enf_log`, a następna generacja tak.
- Poprawki w `analyze_par.py`:
  - nowe pole rundy `enf_rejections`;
  - `rundy_z_odrzuceniem` liczone po `enf_rejections > 0`: **105** zamiast 107. Rozkład: 19 przyjętych po jednym
    odrzuceniu, 7 po dwóch, 76 wykonanych mimo odrzuceń, 3 bez werdyktu ENF (D_ENF = None, czyli kod nieparsowalny dla ENF, po wcześniejszym odrzuceniu; to inne rundy niż 3
    z D detektora = None).
    Dwie rundy wyłączone to przyjęte od razu, z drugą generacją po duplikacie, też przyjętą;
  - `k` w `przyjety_po_{k}` to liczba odrzuceń przed przyjęciem, a nie pozycja wpisu. Na danych E nie zmienia to
    żadnej rundy;
  - odrzucenia raportujemy w dwóch polach: w rundach mierzonych **190**, wszystkie **191**. Różnica to iteracja 7
    przebiegu qwen3.8_27b / splice / losowanie 4: duplikat, odrzucenie przez ENF, znowu duplikat. Bez wykonania,
    więc runda jest poza pomiarem (`bez_wykonania`);
  - pierwszy przyjęty kod liczymy tylko dla rund `przyjety_po_*`: **n = 256** zamiast 257. Czysto (wąsko) na
    ostatnim kodzie 84,0% (wcześniej 84,0%), na pierwszym przyjętym 100% **z konstrukcji** (warunek przyjęcia ENF to ta
    sama definicja „czysto, wąsko”), więc to nie jest wynik.
- Runda wyłączona z liczenia pierwszego przyjętego kodu: north_mini_code_1.0 / credit-approval / losowanie 3,
  iteracja 5. Rev 0 i 1 odrzucone, rev 2 wykonany po wyczerpaniu limitu dwóch prób. Rev 2 odpadł na odsiewie, a
  następna rewizja (rev 3) była duplikatem. Po `duplicate_retry` generator dał rev 4, który ENF przyjął. Licznik prób
  kontraktu jest liczony na iterację (zeruje go `improvement_agent`). Limit nie został więc osiągnięty za wcześnie:
  rozstrzygający był kod wymuszony (rev 2) i runda słusznie jest „wykonana mimo odrzuceń”. Tak samo powstała czwarta
  generacja w trzech rundach `wykonany_mimo_odrzucen` z `enf_n_gen = 4`: qwen / cylinder-bands, losowanie 0, it. 2 i
  losowanie 1, it. 4, oraz runda north opisana wyżej.
- **Przypis do tekstu.** Kategorię wyniku wyznacza pierwszy rozstrzygający wpis generatora. W rundzie north kod
  mierzony (rev 4) jest przyjęty i czysty, a runda należy do „wykonanych mimo odrzuceń”. To jedyna czysta runda tej
  kategorii (1 z 35 w przepływie; bez niej 0 z 74). Podobnie w qwen / credit-approval / losowanie 2, it. 3 pierwszy
  przyjęty kod (rev 0) nie jest przodkiem kodu mierzonego (naprawa debuggera rev 2). Na liczby to nie wpływa.
- Liczby z rozdz. 5.2 potwierdzone na nowym `stats_A.json`: 230 rund przyjętych od razu; 105 rund z odrzuceniem
  (26 przyjętych po regeneracji: 19 + 7; 76 wykonanych mimo odrzuceń; 3 bez rozstrzygnięcia); 8 rund bez analizy
  pierwszego kodu (rundy, w których już pierwsza generacja nie dostała werdyktu ENF: 11 rund bez werdyktu minus 3,
  w których brak werdyktu nastąpił dopiero po odrzuceniu); 256 rund przyjętych, 84% czystych na końcu;
  106 rund z naprawą po przyjęciu, 61% czystych (65/106).

**13.12.2026, M5: wierność a sterowanie (analiza eksploracyjna po recenzji, nie część planu).** Odpowiedź na uwagę
M5 Recenzji-1. Szczegóły i liczby: `par_automation/M5_wiernosc_a_sterowanie.md`. Kod: `experiments/par/m5_regret_sim.py`
i `m5_runlevel.py` (gałąź `par-enf`). Wyniki: `results/par/analysis/M5/`.
- Symulacja sterownika (`ThompsonController`, ustawienia pętli) na zmierzonym P(D | a) z M. Układ czynnikowy:
  wykonanie / przypisanie (W, Npop, N) × bramka (G1, G0). Rozkład zgodny z dok. 08, Tw. 3.4. Wariant przebiegowy z p
  permutacyjnym w komórkach.
- Wybory po obejrzeniu danych (wyników E i M): skale efektów ×1, ×3, ×5; przyporządkowania w siatce („dane”,
  „zgodne”, „przeciwne”); punkty T (7–250); pula kontroli E jako wrażliwość; Δ(∅) = 0 i awaria jako żal (poprawki
  krytyka do wersji 1 z 12.12).
- Sygnał zgodności w symulacji to `contract_ok` z ostatniego wpisu `trial_log` z iteracją ≤ k (jak w pętli; wpis dla
  1569 z 1569 rund M), a nie regex z `compliance_log` (5% rund M się różni). Przebiegi obecne w dwóch korzeniach (21
  przebiegów north) czytane z `main_north2`, jedynej kopii zgodnej z `main_merged`. Trafność θₐ liczona na
  prawdziwych przebiegach M: posterior odtworzony dokładnie (ziarna i próby Bernoulliego pętli; 2276 z 2276
  zalogowanych wyborów), β̂ bez rund danego przebiegu. Surowe katalogi M (`results/worldcist/main`, `main_north2`) skopiowane 13.12 z VM
  172.16.15.29 (tylko odczyt).
- Wynik nie zmienia żadnego testu z rodzin A i B. W manuskrypcie oznaczamy go „exploratory, post-review”.

**13.12.2026, sprostowanie opisu „Niejednoznaczność HINTS” we wpisie z 11.12 (błąd opisu, bez wpływu na liczby).**
Zdanie z 11.12 („W 3 rundach zarówno autor, jak i agent uznali taką zmianę za czystą, a detektor za nieczystą”) jest
nieścisłe. Wpis z 11.12 zostawiamy bez zmian, a poprawną wersję podajemy tutaj.
- **Jak wybrano 3 rundy:** R1025, R8326, R9842. Agent dał w nich czysto = tak, a jednocześnie podał akcje
  {ensemble, ALGORITHM_SELECTION}. Kryterium dotyczyło więc oceny agenta, a nie zgodności autora, agenta i detektora.
- **Sprawdzenie 13.12** (`V1_klucz.json`, `V1_H_oceny.json`, `V1_oceny_agent.jsonl`):
  - R8326 (E, zamówiony ensemble): D = {ensemble, scaling_method}, nieczysta wąsko i ściśle. Autor (H): czysta,
    akcje [ensemble]. To jedyna z trzech rund, która pasuje do opisu z 11.12;
  - R9842 (E, zamówiony ensemble): D = {ensemble}, czysta według detektora. Poza H;
  - R1025 (M, zamówiony ensemble): D = {ensemble}, runda M, poza E1. Poza H.
- „Autor ocenia tak samo” dla R1025 i R9842 opierało się najpewniej na pliku R, który 11.12 wyłączono z analizy.
- **Poprawny opis:** „W 3 rundach (R1025, R8326, R9842) agent podał akcje {ensemble, ALGORITHM_SELECTION} przy
  czysto = tak. Z ocen autora na H dotyczy to R8326 (autor: czysta, detektor: nieczysta)”.
- R1076 (zamówiona ALGORITHM_SELECTION, D = {ALGORITHM_SELECTION, scaling_method}; autor i agent: czysta) to inny
  rodzaj rozbieżności: detektor widzi skalowanie, którego ludzie nie widzą. Nie wynika z HINTS.
- Żadna liczba V1 ani E1 (ii) się nie zmienia: κ, PPV, NPV i p_kor liczone są z ocen, nie z tej listy.

**13.12.2026, M3: budżet niepewności E1 (ii) i moc warunku trafności (analiza opisowa po recenzji, nie część planu).**
Odpowiedź na uwagę M3 Recenzji-1. Kod: `experiments/par/e1_budget.py` (gałąź `worldcist`), wynik:
`results/par/analysis/E1_budget.json`.
- Wejścia i ziarno jak w `e1_validity.py` (ocena główna: agent na 200 rundach E, B = 20 000, ziarno 20261211). Pełny
  bootstrap odtwarza wynik z `E1_ii.json` (Δ = −0,4 pp, dolna granica −10,58 pp; asercja w skrypcie).
- Rozkład wariancji Δ bootstrapem jednej składowej naraz (przebiegi obu ramion albo jedna warstwa V1), kontrola prawem
  propagacji niepewności pierwszego rzędu (GUM). Udziały: PPV w ENF 33%, PPV w kontroli 22%, NPV w kontroli 13%,
  NPV w ENF 6%, przebiegi 26%. Suma wariancji składowych 0,00394 wobec 0,00393 dla pełnego bootstrapu; u(Δ) = 0,063
  z bootstrapu i 0,063 z propagacji.
- Moc warunku (ii) dla prawdziwej różnicy 6 pp (przybliżenie normalne; wariancja V1 ~ 50/n, przebiegów ~ 54/n_par):
  0,25 w obecnym układzie, 0,59 przy PPV i NPV znanych dokładnie (54 pary). Moc 0,8 wymaga np. 400 rund na warstwę i
  254 par albo 1000 rund i 127 par; przy 54 parach jest nieosiągalna.
- Wynik nie zmienia żadnego testu. Potwierdza ocenę po fakcie z dodatku B.1 (moc była zawyżona).

## 14. Walidacja protokołu

### Runda 1 (6.12.2026): wersja 2.0 → 2.1

Uczestniczyli badacz literatury, krytyk (przeliczenia na danych lokalnych) i recenzent.

**Projekt E**
- Jednoczesna kontrola zamiast historycznej.
- North zamiast Devstrala: liczby wierności w wersji 2.0 pochodziły z regexu.
- Wprowadzono zbiór dozwolonych skutków ubocznych A(a).
- Wymuszenie nie obejmuje napraw debuggera; do `collect` dopisano pola.
- 6 losowań, margines 10 pp.

**Przyrząd**
- Regex wycofany; wprowadzono V1 i miarę I.

**Hipotezy i analiza**
- Rodziny A i B; P1 przeniesione do opisu.
- P3 liczone permutacją wartości.
- Zdefiniowano `iter_ok₁₋₇` i reguły dla rund po awarii; poprawiono A1 i A2.

**Teoria i fakty**
- Pojęcia automatyki i teorii uzgodnione z dokumentami 08 i 14.
- North dotyczy podziału s0; rozpisano wersje kodu.
- Testy wycieku przypisane do elementów obudowy; ujawnienia uzupełnione; budżet przeliczony.

### Runda 2 (6.12.2026): wersja 2.1 → 2.2

**Arytmetyka i statystyka (krytyk)**
- Progi Holma dla 3 testów: 0,0167, 0,025, 0,05.
- P2 ma teraz wartość p.
- Decyzje zapadają na poziomie przebiegu lub pary. Bootstrap po zbiorach odrzucony, bo daje pokrycie około 0,90.
- Wrażliwość na poziomie zbiorów: przedział t przy 5 stopniach swobody i test znaków, ze zdefiniowanymi statystykami
  zbioru.
- P4 permutowane w obrębie przebiegu; wrażliwość z blokami rund.

**A(a) (krytyk i recenzent)**
- Zawężony do {class_balancing} przy zmianie algorytmu, z uzasadnieniem z budowy przyrządu.
- Usunięte pozycje martwe, skaler i pozycja dla reguły decyzyjnej.
- Ujawnione, że A(a) ustalono po obejrzeniu M.
- Poprawione zdanie o `STRICT_ALLOWED`.
- Walidacja wersji wąskiej (trafność 0,897, PPV 0,92, NPV 0,87).
- Reguła rozstrzygania między wersją ścisłą a wąską.

**Warunek trafności E1 (oboje)**
- Estymator skorygowany o PPV i NPV z V1, osobno w każdym ramieniu, z wagami warstw.
- Test przecięcia.
- V1 powiększone do 100 rund na ramię; drugi oceniający pracuje na E (po decyzji autora 6.12: zamiast drugiego
  człowieka powtórna ocena autora i ocena agentowa).
- Usuwanie komentarzy i test zgadywania ramienia.
- I bez sekcji IMPORTS i bez sekcji z A(a), bez prawa weta.
- Symulacja mocy warunku przed startem.

**Margines E3 (recenzent)**
- Uzasadnienie merytoryczne bez odwoływania się do mocy.
- Teza „wykluczamy spadek o 10 pp lub więcej”.
- Wyniki osobno dla każdego wykonawcy.
- Moc przy efekcie ujemnym (−3 pp: 0,71; −5 pp: 0,47).

**Interpretacja i układ tekstu (recenzent)**
- Macierz interpretacji (część 6.4).
- Tytuł według rdzenia pracy; Q1–Q3 przeporządkowane; lista materiałów dodatkowych.
- RQ1 WorldCIST rozgraniczone od Q1 i ujęte w liście do redakcji.

**Teoria (krytyk)**
- Z2 i ε_min, brak wymogu stacjonarności w Tw. 2, wariant p̃, tryb maski.
- Niestacjonarność nagrody niezależna od wierności.

**ENF i kod (krytyk)**
- Lider i kandydat po podmianie protokołu (test 3).
- `contract_failed` poza klasami porażek.
- E6: losowania 1–3 i reguła braku identyczności.

**Test wycieku (krytyk)**
- Wstrzyknięcia na plikach po podmianie protokołu.
- Swoistość reguł tylko na kontrolach bez LLM; PPV na odrzuconych kodach z M.

**Drobne**
- Budżet 22 h.
- Liczby projektu E na przekątnej.
- „Podział s0”.
- Zdanie o 17% i 52%.
- „Prawie równe” w A1.
- Przebiegi P2 z mniej niż 2 rundami.
- Symulacje mocy w dodatku B.
- Usunięty roboczy tekst w P1.

### Runda 3 (6.12.2026): wersja 2.2 → 2.3

Krytyk (szybkie sprawdzenie, wszystkie liczby przeliczone, bez błędów arytmetyki).

- Jedna definicja „czysto (wąsko)” w detektorze, ENF i instrukcji: przy zmianie algorytmu dowolna zmiana balansowania;
  uzasadnienie złagodzone (część A(a) to artefakt przyrządu, nie całość); pełna lista `BALANCING_KWARGS`.
- PPV i NPV wprost z warstw V1; czułość, swoistość, κ, AC1 i korekta Rogana–Gladena ważone warstwami.
- Reguła dla warstwy V1 < 50 rund; p̂ w E1 (ii) z równymi wagami par.
- Usunięte puste „w warstwach zbiorów” przy zmianie znaków (E1, E3, P2); nazwa testu i odwołanie (Romano 1990).
- Macierz: „E1 tak, E3 nie” jako „nie wykluczono spadku”.
- Rozjazd wersji ścisła / wąska: teza według ścisłej (jeden wybór).
- „Średnia kwadratowa ważona” w 5.4; etykieta „wszystkie pary, ściśle” w części 10.

Protokół jest gotowy do zamrożenia po decyzjach autora z części 15.

## 15. Do decyzji autora przed zamrożeniem

1. ~~Kontrola jednoczesna~~ **rozstrzygnięte 6.12: tak** (120 przebiegów, około 22 h GPU).
2. **Rozstrzygnięte 6.12: Qwen3.8 i North.** (Było do decyzji: Alternatywa: Qwen3.8 i Devstral, z wyższą niezawodnością, ale prawie tą samą
   wiernością. Kosztem wyboru Northa jest tylko 4 zbiory i mały mianownik rund u tego wykonawcy.)
3. ~~V1~~ **rozstrzygnięte 6.12:** ocenia tylko autor (około 230 rund, 6–8 h, plus powtórka 30 rund); bez
   współautora.
4. ~~Tytuł i akcent~~ **rozstrzygnięte 6.12:** tytuł zmieniony jak w części 1, rdzeń: wierność i interwencja.

## Dodatek A. Instrukcja oceniania (V1 i PPV reguł wycieku)

**A.1. Ocena rundy.** Oceniający widzi:
- zamówioną akcję;
- diff kod lidera → kod rundy, po podmianie protokołu i bez komentarzy.

Oceniający zaznacza:
1. **Wykonana: tak / nie / nie da się ocenić.** „Tak”, jeśli w kodzie zaszła zmiana, która realizuje akcję zgodnie
   z jej opisem w `strategy_contract.HINTS`. Przykłady: inna rodzina modelu dla zmiany algorytmu; inny skaler dla
   `scaling_method`; zmiana wartości lub przestrzeni hiperparametrów tej samej klasy modelu dla HYPERPARAMETERS.
2. **Wszystkie wykonane akcje:** wybór wielokrotny z 9 akcji.
3. **Czysto (wąsko):** „tak”, jeśli wykonana i jeśli poza nią nic się nie zmieniło; wyjątek: przy zmianie algorytmu
   dopuszczalna jest dowolna zmiana balansowania klas (argument wag klas modelu albo sampler).
4. **Zgadywane ramię:** ENF albo kontrola; tylko w rundach E.

Zmiany kosmetyczne nie są akcją: komentarze, nazwy zmiennych, kolejność importów, `random_state`, `n_jobs`,
`verbose`.

**A.2. PPV reguł wycieku.** Dla kodu odrzuconego przez regułę oceniający rozstrzyga, czy kod faktycznie dopuszcza
informację spoza foldu treningowego do dopasowania. Możliwe odpowiedzi: tak / nie / nie da się ocenić, z jednym
zdaniem uzasadnienia.

## Dodatek B. Symulacje mocy (wypełniane przed startem E i przed liczeniem rodziny B, z datą)

**B.1. Warunek trafności E1 (ii), 6.12.2026, przed startem E.** Skrypt `experiments/par/power_e1.py`.

**Założenia:**
- detektor: czułość 0,89, swoistość 0,91 (wersja wąska), jednakowe w obu ramionach;
- Qwen3.8: 36 przebiegów na ramię, średnio 6,8 rundy z D na przebieg, wierność kontroli 0,60;
- North: 24 przebiegi, 4,4 rundy, wierność 0,39 (przekątna M);
- efekt przebiegu: SD 0,15;
- V1: n rund na warstwę na ramię;
- bootstrap: 400 powtórzeń, 400 symulacji.

| Prawdziwy efekt ENF | V1 50 na warstwę (100 na ramię) | V1 100 na warstwę |
|---|---|---|
| +10 pp | 0,53 | 0,65 |
| +15 pp | 0,82 | 0,92 |
| +20 pp | 0,96 | 0,99 |

**Decyzja:** V1 zostaje przy 100 rundach na ramię. Moc ≥ 0,8 osiągamy od efektu +15 pp. Przy efekcie +10 pp warunek
trafności ma moc około 0,5, co zapisujemy jako ograniczenie. Moc E1 (i), czyli testu na detektorze, jest bliska 1
przy każdym z tych efektów.

**B.2. P2–P4, 7.12.2026, przed liczeniem rodziny B.** Skrypt `experiments/par/power_p234.py`, wynik
`results/par/analysis/power_p234.json`.

**Założenia:**
- dane syntetyczne z M: przekątna (planista = wykonawca), bez nieudanych planów; przebiegi losowane ze zwracaniem
  w liczbie R (84);
- te same funkcje testów co w `analyze_par.py`; próg 0,0167 (najostrzejszy w Holmie);
- 200 symulacji, 499 permutacji w teście (ziarno 20261212);
- P2: nachylenia b_i z M (n = 57, średnia +0,006, SD 0,069) przesunięte do zadanej średniej;
- P3 i P4: osłabienie efektu z M przez tasowanie kolejności wartości w przebiegu (P3) albo etykiet akcji w przebiegu
  (P4) z prawdopodobieństwem q.

| Test | Wariant | Moc |
|---|---|---|
| P2 | prawdziwe średnie nachylenie −0,5 / 0 / +0,5 pp na rundę | 0,03 / 0,15 / 0,45 |
| P3 | efekt jak w M (q = 0) / połowa (q = 0,5) / q = 0,75 | 0,25 / 0,12 / 0,05 |
| P4 | efekt jak w M (q = 0) / q = 0,5 / q = 0,75 | 0,95 / 0,33 / 0,08 |

**Decyzja:** testy zostają bez zmian. P2 i P3 mają moc znacznie poniżej 0,8, więc brak odrzucenia opisujemy jako
„nie wykazano” (część 5.4), a nie jako dowód braku efektu. P4 ma moc około 0,95 przy efekcie jak w M.
