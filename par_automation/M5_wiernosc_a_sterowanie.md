# M5: wierność wykonania a jakość sterowania (PAR-2, wersja 2.4 z 13.12.2026)

Odpowiedź na uwagę **M5** z Recenzji-1: praca nie pokazuje, że niska wierność szkodzi sterownikowi przez błędne
przypisanie nagrody. Zrobione są oba warianty proponowane przez recenzenta:
- (1) główny: symulacja sterownika na zmierzonym P(D | a);
- (2) uzupełniający: analiza na poziomie przebiegu, w tym trafność θₐ odtworzona z prawdziwych przebiegów.

**Status: analiza eksploracyjna po recenzji** (wpis §13 protokołu, 13.12.2026). Po obejrzeniu danych wybrano: skalę
efektów (×1, ×3, ×5), przyporządkowania w siatce, punkty T oraz pulę kontroli E jako wrażliwość.

Kod: gałąź `par-enf`, `experiments/par/m5_regret_sim.py` i `experiments/par/m5_runlevel.py`.
Wyniki: `results/par/analysis/M5/m5_regret_sim.json` i `m5_runlevel.json`.
Surowe przebiegi M (`results/worldcist/main`, `main_north2`, z `strategy_log` i `trial_log`) skopiowano 13.12 z VM
172.16.15.29 (tylko odczyt).

Historia wersji (liczby z wcześniejszych wersji są nieaktualne):
- wersja 2: poprawki po pierwszej rundzie krytyka i recenzenta;
- wersja 2.1: μ̃ = μ w komórkach z nagrodą z μ(a), rozkłady po jednej ścieżce, poprawione sformułowania;
- wersja 2.2: sygnał zgodności z `trial_log` (`contract_ok`, który czyta pętla) zamiast regexu z `compliance_log`,
  trafność θₐ na prawdziwych przebiegach;
- wersja 2.3 (trzecia runda krytyka): właściwa kopia przebiegów obecnych w dwóch korzeniach (`main_north2` przed
  `main`), dokładne odtworzenie posteriora sterownika (próby Bernoulliego, ziarna pętli) zamiast wygładzonego,
  `contract_ok` jako ostatni wpis z iteracją ≤ k (jak w pętli);
- wersja 2.4 (PAR-8, krytyk rękopisu): sprostowanie interpretacji żalu decyzyjnego pętla − W na M przy T = 250.
  Przedział −0,040 ± 0,033 (±1,96 SE) nie obejmuje zera, więc pętla ma żal nieco niższy niż wierny wykonawca, a nie
  „równy w granicach błędu”. Liczby bez zmian.

## Wnioski

1. **Przy budżecie eksperymentu (7 decyzji) sterownik praktycznie się nie uczy, niezależnie od wierności.**
   - **Prawdziwe przebiegi M.** Posterior odtworzony dokładnie z logów (zgadza się 2276 z 2276 zalogowanych wyborów):
     średnio 4,1 aktualizacji jakości i obserwacje dla 2,9 z 9 akcji.
   - **Trafność posteriora.** ρ(θ̂, β̂) = 0,03 [−0,00; 0,06], mediana 0, a w 12% przebiegów θ̂ pozostaje płaskie. β̂
     liczone bez rund danego przebiegu.
   - **Symulacja z wiernym wykonawcą.** 3,9 akcji z obserwacją i ρ(θ̂, μ) = 0,04, czyli ten sam rząd wielkości (to nie
     ta sama wielkość: na przebiegach odniesieniem jest β̂ z szumem, w symulacji prawdziwe μ).
   - **Przyczyna to rachunek, nie wierność:** T = 7 < K = 9, η-podłoga 0,10, a luki między akcjami są małe wobec
     szumu (rachunek niżej).
   - **Wpływ niewierności na wynik przy T = 7 jest pomijalny:** +0,004 ± 0,001 accuracy·runda, czyli około 0,05 pp na
     rundę. To poniżej rozdzielczości E4, więc wynik jest **zgodny** z brakiem efektu w E4 (ale go nie wyjaśnia, bo
     symulacja nie modeluje ENF).
   - **Na prawdziwych przebiegach trafność θ̂ nie zależy od udziału rund niejednoznacznych** (ρ = −0,02, p = 0,72,
     permutacja w komórkach).
2. **Przy T = 250 niewierny wykonawca ma żal zrealizowany o 9% wyższy niż wierny (2,50 wobec 2,28).**
   - Różnica 0,21 to około 25% osiągalnego zysku (T·E[μ*] ≈ 0,85; wierny sterownik przy tym horyzoncie i tak traci
     więcej, niż zyskuje).
   - **Różnicę w całości wyjaśnia koszt wykonania** (składnik liniowy z Tw. 3.4): 0,220; pozostałe składniki znoszą
     się (−0,005).
   - Koszt wykonania na rundę rośnie z T: 0,07 → 0,07 → 0,08 → 0,09 pp przy T = 7, 30, 120 i 250. Wartości odniesienia
     to 0,057 pp przy wyborze jednostajnym i 0,33 pp przy sterowniku w pełni nauczonym.
3. **Błędne przypisanie nagrody samo w sobie szkodzi mało przy zmierzonych efektach.**
   - Przy bramce jak w pętli: żal decyzyjny +1,6% (+0,042 ± 0,017), ρ(θ̂, μ) −0,032 ± 0,015.
   - Bez bramki: +3,6% (+0,098 ± 0,022), ρ −0,045 ± 0,016.
   - Przy efektach ×3 i ×5 (β punktowe, z bramką): +5,1% i +7,4%.
   - Zgadza się to z Lematem 3.1: księgowanie na zamówionej akcji daje poprawnego bandytę nad ramionami
     efektywnymi, a niewierność kompresuje luki (Wn. 3.3), zamiast obciążać estymator.
4. **Wybór ważony wiernością (θ̃·ε̃) i bramka `contract_ok` mogą stratę zmniejszyć albo zwiększyć.**
   - **Na M pomagają.** Bramka i ε obniżają żal decyzyjny o 4,9% wobec wariantu bez nich i z nadmiarem
     równoważą błędne przypisanie: żal decyzyjny pętli jest nieco niższy niż wiernego wykonawcy (−0,040 ± 0,033,
     przedział [−0,073; −0,008]; −1,5%). Najgorsza
     akcja (`decision_rule`) jest też najrzadziej zgodna (0,63), choć ogólna korelacja β ze zgodnością jest bliska
     zera (ρ = 0,07).
   - **Na kontroli E szkodzą.** Żal decyzyjny pętli jest o 10% wyższy niż z wiernym wykonawcą. Najlepsza akcja na E
     (ensemble, +0,028) ma zgodność 0,88, druga (ALGORITHM_SELECTION) 0,73, a feature_selection i class_balancing
     0,95–0,98 (ρ β ze zgodnością −0,37).
   - **Siatka.** Przy „najgorsza akcja = najmniej zgodna” pętla wybiera lepiej od wiernej (żal decyzyjny −0,53), przy
     przyporządkowaniu przeciwnym gorzej (+0,64).
   - Jest to wynik Della Penny i in. (2016) na naszych danych: niezgodność może pomagać albo szkodzić.

**Najsilniejsza uczciwa teza:** przy budżecie 7 decyzji sterownik w tej pętli praktycznie się nie uczy (na
prawdziwych przebiegach 2,9 z 9 akcji z obserwacją, trafność posteriora ρ ≈ 0,03), a wierność wpływa na wynik
pomijalnie. Przy długim horyzoncie niewierność kosztuje głównie przez składnik liniowy z Tw. 3.4. Wybór ważony
wiernością może tę stratę zmniejszyć albo zwiększyć, zależnie od tego, czy wykonawca myli się częściej przy akcjach
złych, czy dobrych. Samo błędne przypisanie nagrody ma mały skutek, który rośnie ze skalą efektów akcji.

## Metoda

**Ujęcie (dok. 08 §3).** Księgowanie na zamówionej akcji (Chosen) to bandyta nad ramionami efektywnymi
μ̃_a = E[nagroda | a] (Lemat 3.1). Tw. 3.4 rozkłada stratę wobec wiernego wykonawcy na:
- składnik liniowy, czyli wartość traconą na niezgodności;
- żal efektywny przeskalowany przez kompresję luk.

Symulacja liczy oba składniki na zmierzonej macierzy P(D | a) **bez Założenia A**. W M tylko 29% niewykonań to
„brak zmiany” (D = ∅, 79 z 270), wobec 73% w pomiarze z dok. 08.

**Sterownik.** Klasa `ThompsonController` z repozytorium, w ustawieniach pętli:
- η = 0,10, a priori płaskie, `bernoulli=True` (`cross_replay.initial_state`), wybór po θ̃·ε̃;
- wierność uczona z sygnału zgodności;
- jakość uczona tylko wtedy, gdy kod działa i sygnał ≠ False;
- nagroda `headroom` r = Δ / (1 − b₀) na koncie zamówionej akcji.

Sygnałem zgodności jest `contract_ok` z ostatniego wpisu `trial_log` z iteracją ≤ k (to czyta `improvement_agent`),
None → zgodna. Wpis jest dla wszystkich 1569 rund M. Od regexu z `compliance_log` różni się w 5% rund. Przebiegi
obecne w obu korzeniach (north, zbiory s0: 21 z rundami w M) czytane są z `main_north2`, bo tylko ta kopia zgadza się
z `main_merged`.

**Środowisko.** Stacjonarne, jedno typowe zadanie, 9 akcji, bez maski wykonalności.
- Efekt wykonania: Δ(D) = c + Σ_{d∈D} β_d + e dla D ≠ ∅ i **Δ(∅) = 0**. W danych 83% rund z D = ∅ ma Δ dokładnie 0,
  a średnia wynosi −0,0003.
- β i c z MNK na 1225 rundach M z wynikiem, z efektami zbiorów i wskaźnikiem D = ∅. Wartości: c = −0,0050,
  e z reszt rund z D ≠ ∅, b₀ = 0,832.
- Wykonanie: dla zamówionej a losujemy rundę M z tą zamówioną akcją. Z rundy bierzemy trójkę (D z detektora AST,
  czy kod działa, sygnał zgodności), czyli łączny rozkład zmierzony.
- Awaria oznacza brak wyniku, lider zostaje i Δ = 0.
- Niepewność β: w każdej replikacji β ~ N(β̂, Σ̂). Siatka używa β punktowego.
- W 15% replikacji μ* < 0 (każda akcja szkodzi; β ~ N(β̂, Σ̂), E[μ*] = 0,0034). Wtedy awaria i D = ∅ dają ujemny żal na rundę.

| akcja | β̂ (Δacc) | ± SE | czysto-wąsko | zgodność (`contract_ok`) | działa |
|---|---|---|---|---|---|
| ALGORITHM_SELECTION | +0,0066 | 0,0046 | 0,47 | 0,82 | 0,73 |
| derived_features | +0,0044 | 0,0036 | 0,68 | 0,94 | 0,78 |
| HYPERPARAMETERS | +0,0013 | 0,0037 | 0,50 | 0,95 | 0,76 |
| ensemble | +0,0012 | 0,0043 | 0,70 | 0,91 | 0,84 |
| encoding_method | −0,0003 | 0,0047 | 0,37 | 0,68 | 0,73 |
| class_balancing | −0,0018 | 0,0035 | 0,65 | 0,98 | 0,82 |
| scaling_method | −0,0044 | 0,0037 | 0,60 | 0,84 | 0,90 |
| feature_selection | −0,0145 | 0,0035 | 0,60 | 0,98 | 0,82 |
| decision_rule | −0,0269 | 0,0043 | 0,53 | 0,63 | 0,68 |

SE są duże w porównaniu z różnicami. Od zera o więcej niż 2 SE odróżniają się tylko `feature_selection` i
`decision_rule`.

**Układ czynnikowy.**

| czynnik | poziomy |
|---|---|
| wykonanie / przypisanie | **W**: wierne, D = {a}; **Npop**: D z danych, ale nagroda z μ(a), czyli przypisanie poprawne (wyrocznia); **N**: D z danych, nagroda z μ(D) na koncie a, jak w pętli |
| bramka | **G1**: sygnał zgodności z danych dla bramki jakości i dla ε̃, jak w pętli; **G0**: bez bramki, ε̃ zawsze „zgodne” |

- Pętla to N·G1, wierny wykonawca to W·G0. W·G1 jest komórką konstrukcyjną: wierny wykonawca z sygnałem zgodności
  niewiernego.
- Kontrasty: koszt wykonania Npop − W; błędne przypisanie N − Npop; kanał bramki i wierności G1 − G0.
- Rozkład pętla − W ma dwie ścieżki: przypisanie przy G1 plus bramka przy W, albo bramka przy N plus przypisanie przy
  G0. Podajemy składniki jednej ścieżki naraz.
- Losowania β, ziarno sterownika i strumień losowań są wspólne. Parowanie jest pełne między W a Npop (te same
  wybory). Między pozostałymi komórkami działa tylko do pierwszej rozbieżności wyborów, co zwykle następuje w
  pierwszych kilkudziesięciu rundach. Przedziały liczone na różnicach parami pozostają poprawne.

**Miary.**
- żal decyzyjny Σ(μ* − μ_{a_t});
- żal zrealizowany Σ(μ* − g_t), gdzie g_t = μ(D_t), a przy awarii 0;
- ρ Spearmana (θ̂, μ) i (θ̂, μ̃). μ̃ z puli w komórkach N, a w W i Npop μ̃ = μ. Żali efektywnych nie porównujemy
  między komórkami, bo μ̃ zależy od komórki;
- P(argmax θ̂ = argmax μ), remisy losowo;
- liczba akcji z ≥ 1 obserwacją jakości.

Jednostka żalu: accuracy·runda (0,01 = 1 pp przez jedną rundę). Procenty kontrastu liczone są wobec komórki
odejmowanej w tym samym T (np. przypisanie wobec Npop, pętla wobec W·G0). 2000 replikacji, siatka i E po 1000.
Przedziały to ±1,96 SE.

**Dlaczego przy T = 7 nie ma czego się nauczyć (rachunek).**
- Luki β do najlepszej akcji to 0,002–0,034 accuracy. Po skali headroom (÷0,168) i mapowaniu (r+1)/2 dają różnicę
  średniej Bernoulliego około 0,007–0,10 na pociągnięcie, przy wariancji około 0,25.
- Do rozróżnienia akcji przy największej luce potrzeba rzędu 10² pociągnięć na akcję, przy najmniejszej ponad 10⁴.
- Przy T < K żal jest z konieczności liniowy (dolne ograniczenia minimaksowe Ω(√(KT)), Lattimore i Szepesvári 2020,
  rozdz. 15; ograniczenia zależne od luk dla TS, Agrawal i Goyal 2017).
- Trudność wynika ze skali nagrody i małych efektów akcji, a nie z wierności. Tak samo opisuje to „uwaga o skali
  nagrody” w dok. 08 §3.

## Wyniki: scenariusz główny (β niepewne, pula M)

| T | żal zrealizowany W·G0 | pętla − W: wynik | pętla − W: decyzyjny | koszt wykonania (G1) | przypisanie: decyzyjny G1 / G0 | przypisanie: ρ G1 / G0 | bramka (N): decyzyjny | ρ(θ̂, μ) W / pętla | akcje z obs. W / pętla |
|---|---|---|---|---|---|---|---|---|---|
| 7 | 0,071 | +0,004 ± 0,001 | −0,002 ± 0,001 | +0,005 ± 0,001 | −0,000 / +0,000 | −0,005 ± 0,004 / −0,007 ± 0,005 | −0,002 ± 0,001 | 0,04 / 0,04 | 3,9 / 3,6 |
| 30 | 0,296 | +0,018 ± 0,004 | −0,008 ± 0,005 | +0,022 ± 0,002 | +0,001 / +0,002 | −0,010 / −0,017 | −0,010 ± 0,004 | 0,07 / 0,04 | 7,8 / 7,3 |
| 120 | 1,135 | +0,082 ± 0,013 | −0,039 ± 0,016 | +0,099 ± 0,005 | +0,010 / +0,037 | −0,023 / −0,042 | −0,076 ± 0,016 | 0,15 / 0,08 | 9,0 / 8,8 |
| 250 | 2,282 | +0,214 ± 0,025 | −0,040 ± 0,033 | +0,220 ± 0,009 | +0,042 ± 0,017 / +0,098 ± 0,022 | −0,032 ± 0,015 / −0,045 ± 0,016 | −0,138 ± 0,033 | 0,20 / 0,13 | 9,0 / 9,0 |

- **Żal decyzyjny pętla − W przy T = 250: −0,040 ± 0,033.** Ścieżka przez G1: przypisanie +0,042 i bramka przy
  wiernym −0,082. Ścieżka przez G0: bramka przy niewiernym −0,138 i przypisanie +0,098. Na M kanał wierności
  z nadmiarem równoważy błędne przypisanie: przedział [−0,073; −0,008] nie obejmuje zera, więc pętla ma żal decyzyjny
  nieco niższy niż wierny wykonawca.
- **Trafność względem ramion efektywnych.** ρ(θ̂, μ̃) w pętli wynosi 0,135 wobec 0,20 dla wiernego (gdzie μ̃ = μ).
  Niewierność utrudnia więc uczenie także celu efektywnego, przez kompresję luk i rzadsze obserwacje przy bramce.
- **T = 7.** Kontrasty uczenia są pomijalne. Liczba akcji z obserwacją spada z 3,9 do 3,6 przez bramkę.

## Siatka wrażliwości (β punktowe, T = 250, 1000 replikacji)

Przyporządkowanie posortowanych β̂ do akcji według zgodności (`contract_ok`):
- „zgodne”: najgorsza akcja jest najmniej zgodna;
- „przeciwne”: najgorsza akcja jest najbardziej zgodna;
- „dane”: przyporządkowanie z M.

| przyporządkowanie | skala | ρ W | pętla − W: decyzyjny | pętla − W: wynik | przypisanie (G1): decyzyjny | bramka (N): decyzyjny |
|---|---|---|---|---|---|---|
| dane | ×1 | 0,20 | −0,08 ± 0,04 | +0,17 ± 0,03 | +0,04 ± 0,02 | −0,15 ± 0,04 |
| dane | ×3 | 0,47 | +0,31 ± 0,09 | +1,08 ± 0,07 | +0,28 ± 0,06 | −0,16 ± 0,09 |
| dane | ×5 | 0,63 | +1,10 ± 0,12 | +2,39 ± 0,09 | +0,60 ± 0,09 | −0,03 ± 0,12 |
| zgodne | ×1 | 0,20 | −0,53 ± 0,04 | −0,44 ± 0,03 | +0,02 ± 0,02 | −0,61 ± 0,04 |
| zgodne | ×3 | 0,48 | −0,69 ± 0,08 | −0,50 ± 0,06 | +0,19 ± 0,06 | −1,28 ± 0,09 |
| zgodne | ×5 | 0,63 | −0,58 ± 0,12 | −0,23 ± 0,09 | +0,40 ± 0,10 | −1,62 ± 0,14 |
| przeciwne | ×1 | 0,18 | +0,64 ± 0,05 | +1,13 ± 0,04 | +0,06 ± 0,03 | +0,58 ± 0,05 |
| przeciwne | ×3 | 0,46 | +1,76 ± 0,09 | +3,31 ± 0,07 | +0,18 ± 0,08 | +1,46 ± 0,09 |
| przeciwne | ×5 | 0,63 | +2,87 ± 0,12 | +5,44 ± 0,09 | +0,31 ± 0,09 | +2,27 ± 0,13 |

- **Przypisanie.** Skutek jest nieujemny i rośnie ze skalą efektów we wszystkich przyporządkowaniach. Przy ×1 jest
  mały, ale odróżnialny od zera (z ≈ 2,0 przy „zgodne”, 3,9 przy „przeciwne”, 4,1 przy „dane”).
- **Przypisanie a kanał wierności.** Przy przyporządkowaniu „zgodne” i „przeciwne” przeważa kanał wierności. Przy
  przyporządkowaniu z danych M i dużej skali przeważa przypisanie (×5: +0,60 wobec −0,03).
- **Znak kanału wierności** zmienia się razem z przyporządkowaniem. Przy „zgodnym” niewierny wykonawca z
  ε-ważeniem wybiera lepiej od wiernego: to mechanizm z Lematu 3.5, w którym niewierność „chowa” złe akcje. Siła tego
  mechanizmu zależy od korelacji jakości akcji ze zgodnością, a nie od udziału „braku zmiany” (we wszystkich
  przyporządkowaniach ten sam, 29%). Na M korelacja jest bliska zera (ρ = 0,07), a efekt niesie głównie
  `decision_rule`.

**Kontrola E (własne β, pula i sygnał `contract_ok`, β niepewne, T = 250; tu korzeń jest jeden).**
- Pętla − W: żal decyzyjny +0,49 ± 0,08 (+10%), wynik +0,41 ± 0,07 (+8%), ρ −0,06 ± 0,03.
- Rozkład żalu decyzyjnego, dwie ścieżki:
  - bramka przy wiernym +0,33 ± 0,09 i przypisanie przy G1 +0,16 ± 0,06 (+3%);
  - bramka przy niewiernym +0,21 ± 0,08 i przypisanie przy G0 +0,28 ± 0,06.
- Koszt wykonania (żal zrealizowany): +0,044 ± 0,020 przy G1 i +0,069 ± 0,023 przy G0. Składnik liniowy przy
  sterowniku nauczonym to +0,39 pp na rundę, przy wyborze jednostajnym −0,05 pp, więc na E koszt wykonania zależy od
  tego, które akcje sterownik wybiera.
- β z E różnią się od β z M (np. ensemble +0,028 wobec +0,001), więc ta wrażliwość pokazuje zakres zjawiska, a nie
  drugi pomiar tej samej wielkości.

## Wariant (2): poziom przebiegu (eksploracyjny)

**Udział rund niejednoznacznych a wynik.** Obie wielkości (udział rund nie czysto-wąsko, cv_accuracy) są centrowane w
komórce wykonawca × zbiór. p liczone permutacją udziałów w komórkach (10 000 permutacji).

| dane | przebiegi | komórki | nachylenie (acc na 100% rund niejedn.) | p (perm.) | ρ Spearmana | p ρ (perm.) |
|---|---|---|---|---|---|---|
| M | 248 | 58 | −0,012 | 0,54 | −0,20 | 0,005 |
| E kontrola | 55 | 10 | +0,004 | 0,81 | −0,01 | 0,93 |
| E ENF | 54 | 10 | −0,004 | 0,76 | +0,13 | 0,40 |

- Związku liniowego nie ma. Przedziały bootstrapowe są w JSON, ale przy 10 komórkach (E) mają słabe pokrycie, więc
  ich nie podajemy.
- ρ w M jest ujemne. Udział rund niejednoznacznych zależy jednak od polityki (które akcje zamówiono) i od trudności
  przebiegu, więc wyniku nie interpretujemy przyczynowo.

**Trafność θₐ na prawdziwych przebiegach M (285 przebiegów z logami).**
- Posterior sterownika odtworzony **dokładnie**: w iteracji k `ThompsonController(seed·10000 + k, bernoulli=True)`
  ze stanem z `from_dict`, kolejność select → update_compliance → update, `allowed` z `dozwolone`, `contract_ok` jak
  w pętli. Odtworzenie daje 2276 z 2276 zalogowanych wyborów.
- Trafność to ρ Spearmana (θ̂ końcowe, β̂). β̂ liczone **bez rund danego przebiegu**, bo z tych samych rund ρ byłoby
  dodatnie z konstrukcji.

| miara | wartość |
|---|---|
| aktualizacje jakości na przebieg (średnio) | 4,1 |
| akcje z ≥ 1 obserwacją (średnio, z 9) | 2,9 |
| ρ(θ̂, β̂ bez przebiegu), średnio | 0,03 [−0,00; 0,06] (bootstrap po komórkach), mediana 0 |
| przebiegi z płaskim θ̂ (ρ = 0) | 12%; bez nich ρ = 0,03 |
| wariant wygładzony (wartość oczekiwana (r+1)/2 zamiast próby Bernoulliego), dla porównania | 0,11 |
| ρ a udział rund niejednoznacznych (w komórce) | −0,02, p = 0,72 (perm.) |

Losowe aktualizacje Bernoulliego przy nagrodach bliskich 0,5 zacierają nawet ten słaby sygnał, który niosą nagrody:
wariant wygładzony miałby ρ = 0,11. Związku trafności z wiernością w przebiegu nie widać.

## Ograniczenia

- **Stacjonarność.** W pętli lider się zmienia i efekty akcji maleją po poprawie. Dotyczy to obu komórek każdego
  kontrastu.
- **Szum w symulacji łączy zbiory.** Reszty e zawierają interakcje akcja × zbiór, a w jednym przebiegu zbiór jest
  stały. Trafność posteriora na prawdziwych przebiegach (0,03) jest jednak tego samego rzędu co w symulacji (0,04).
- **β obserwacyjne.** Pochodzą z danych zebranych przez politykę Chosen, więc możliwe są zakłócenia. D z detektora
  o PPV 0,80–0,84 (V1) to błąd w zmiennych objaśniających, który ścieśnia β ku zeru. Korekty D przez macierz pomyłek
  z V1 nie robiliśmy.
- **Brak maski wykonalności** i jedno typowe zadanie (c, b₀).
- **Wartość 0,33 pp** zakłada, że nauczony sterownik wybiera argmax G_N. W G1 uczy się argmax μ̃. Tutaj oba wskazują
  derived_features.
- **ENF nie jest modelowane**: odrzucenia, utracone rundy, koszt. Brak więc empirycznego T* i bezpośredniego
  przełożenia na E4.
- **M5 to analiza poza zakresem twierdzeń o czasie dojścia do celu** (Tw. 2 / 2G). Opiera się na rozkładzie z
  Tw. 3.4.

## Literatura do osadzenia

- Della Penna, Reid, Balduzzi (2016), *Compliance-Aware Bandits*, arXiv:1602.02852: tryby Chosen, Comply i Actual;
  niezgodność pomaga albo szkodzi.
- Kallus (2018), *Instrument-Armed Bandits*, ALT, PMLR 83:529–546: zamówione ramię jako instrument; różne pojęcia
  żalu przy niepełnej kontroli (nasze μ wobec μ̃).
- Lykouris, Mirrokni, Paes Leme (2018), STOC, arXiv:1803.09353, oraz Gupta, Koren, Talwar (2019), COLT,
  PMLR 99:1562–1578: kontrast z nagrodami skażonymi adwersarialnie. U nas zanieczyszczenie jest stochastyczne i
  stacjonarne, więc wchłaniają je ramiona efektywne (stąd termin „niejednoznaczność przypisania”, a nie „skażenie”).
- Agrawal i Goyal (2017), J. ACM 64(5):30; Lattimore i Szepesvári (2020), *Bandit Algorithms*, rozdz. 15.

## Propozycja do manuskryptu (dla Michała)

Krótko w Dyskusji, pełny opis w dodatku z dopiskiem „exploratory, post-review”:
> An exploratory analysis (Appendix X) separates the effects of low fidelity. At the budget used here (seven
> decisions, fewer than the nine actions), the controller learns practically nothing, regardless of fidelity. We
> reconstructed the posterior exactly from the logs of the M runs (all 2,276 logged choices reproduced). It has
> quality observations for 2.9 of 9 actions on average, and its Spearman correlation with action effects estimated
> from the other runs is 0.03 [−0.00, 0.06]. This correlation is unrelated to the share of ambiguous rounds in the
> run. A simulation of the same controller on the measured execution matrix P(D | a) puts the effect of fidelity on
> the outcome at about 0.05 pp per round, below the resolution of E4. Over 250 decisions the unfaithful executor has
> 9% higher realised regret than a faithful one, almost entirely through the linear execution term of Theorem 3.4:
> the executor does something other than what was requested, and no controller can recover that value.
> Misattribution of reward alone raises decision regret by about 2% at the measured effect sizes (4% without the
> compliance gate, 7% with effects five times larger). This is consistent with Lemma 3.1: chosen-arm accounting
> yields an unbiased bandit over effective arms, whose gaps are compressed. Fidelity-weighted selection can offset
> or amplify the loss, depending on whether the executor fails more often on bad or on good actions. With the
> effects and compliance measured in M it more than offsets the misattribution: decision regret is slightly lower
> than with a faithful executor (−1.5%). With those measured in the
> control arm of E, decision regret is 10% higher. This echoes Della Penna et al. (2016).
