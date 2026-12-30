# Architektura MLAgents: artykuł IFAC 2025 a stan obecny (WorldCIST'27)

Stan na 1.12.2026. Punkt odniesienia: Kuzniar, Madera, Kluska, Maczka, Zabinski, „A Multi-Agent Architecture for
Automated Machine Learning Pipeline Synthesis with Adaptive Control”, *IFAC PapersOnLine* 59-36 (2025) 72–77,
doi:10.1016/j.ifacol.2026.03.013. Kod z tamtego czasu to commit `da72f9c` z 18.09.2025 („Refactoring, new
datasets, token and execution time tracking”).

## 1. Porównanie

| Element | IFAC 2025 | Teraz (WorldCIST) |
|---|---|---|
| **Przebieg grafu** | prosty ciąg: Data → Target → Feature → CodeGen → Execution → Validation → Improvement (opcjonalny) | to samo, ale z dwoma nowymi węzłami: **sonda bez LLM** (`portfolio_probe`) między Target i Feature oraz **debugger** w pętli naprawy |
| **Modele** | jeden model, GPT-4o w chmurze | lokalne modele open-weight (Ollama, 4-bit); **każda rola może mieć inny model**, co umożliwia krzyżowanie planista × wykonawca |
| **Prywatność** | główna teza: do LLM trafiają tylko podsumowania danych, a dane zostają lokalnie | zasada ta sama; modele i tak działają lokalnie |
| **Naprawa błędów** | executor analizuje błąd przez LLM, bez osobnej pętli naprawy | osobny **debugger**, do 3 uruchomień kodu na rundę |
| **Walidacja** | **agent LLM** z trzema stanami (passed / needs improvement / failed), zatrzymuje pętlę po osiągnięciu celu | **reguła z progiem, bez LLM**; w badaniu bez wcześniejszego zatrzymania, zawsze pełne 8 rund |
| **Ocena modelu** | skrypt sam liczy accuracy, a wynik odczytujemy z jego wyjścia | **stały protokół oceny wstawiany w znaczniki sekcji** (10-krotna CV), więc model nie może napisać własnej walidacji; do tego strażnik zadania, statyczny odsiew wycieku i próbne uruchomienie na małej próbce |
| **Znaczniki sekcji** | podmiana sekcji regexem, żeby zmieniać tylko jeden fragment | to samo; dodatkowo skrypt bez wymaganych znaczników jest odrzucany jako nieudane uruchomienie |
| **Thompson: ramiona** | w artykule 4 (th, ca, mfe, ap); w kodzie z tamtego czasu 6 (hiperparametry, algorytm, selekcja cech, skalowanie, kodowanie, balansowanie klas) | **9**: doszły nowe cechy, reguła decyzyjna i ensemble |
| **Thompson: prior i nagroda** | Beta(1,1), nagroda 1, gdy accuracy wzrosła | Beta z **podłogą** (poprawka do twierdzenia o zbieżności), maska niewykonalnych akcji, aktualizacja Bernoulliego; opcjonalnie prior od LLM albo z logów; obok kontrolery kontekstowe (`mlagents/control/`) |
| **Czy akcja została wykonana** | zakładane („high-fidelity actuation” dzięki znacznikom) | **mierzone** po każdej rundzie, porównaniem kodu z liderem (opis w części 2) |
| **Duplikaty** | brak | wykrywane odciskiem konfiguracji, z ponowną generacją do 3 razy |
| **Parser odpowiedzi** | `json.loads` plus czyszczenie | tolerancyjny parser (pierwszy obiekt JSON, poprawka z 28.11.2026) |
| **Logowanie** | tokeny i czas na przebieg | tokeny, czas, `finish_reason`, długość promptu i digest modelu dla każdego wywołania (`events.jsonl`); każda wersja kodu zapisana jako `code_<iteracja>_<rewizja>.py` |
| **Eksperymenty** | 3 zbiory (CNC drilling, heart disease, red wine), po 3 przebiegi, accuracy porównana z wynikami z literatury | 6 zbiorów OpenML-CC18, 2 ukryte foldy, 300+ przebiegów, sonda bez LLM, test wycieku z fałszywymi etykietami, protokół zapisany przed danymi, testy permutacyjne |

### Co z tego wynika

1. **Najważniejsza zmiana:** pętla przestała ufać modelowi tam, gdzie da się to sprawdzić regułą. W IFAC model sam
   liczył swój wynik, a walidację robił LLM. Teraz ocenę, walidację i odsiew wycieku robią stałe reguły, a LLM
   tylko pisze i naprawia kod. To konsekwentna realizacja zasady „hybrid intelligence” z IFAC (LLM do zadań
   kreatywnych, reguły do krytycznych). Validation Agent przeszedł z grupy LLM do grupy bez LLM.
2. **Thompson:** rdzeń jest ten sam (Beta-Bernoulli), ale ramion jest więcej, jest podłoga i maska. Przede wszystkim
   mierzymy teraz, czy wykonawca naprawdę wykonuje zamówioną akcję. W IFAC było to założenie (część 3).
3. **Niezgodność do zapamiętania:** artykuł IFAC opisuje 4 strategie, a kod z tamtego czasu miał 6. Cytując IFAC,
   nie podawać liczby ramion; wystarczy „Thompson sampling over improvement strategies [Kuzniar et al.]”.
4. **Bezpieczeństwo:** w commicie `da72f9c` jest zacommitowany plik `.env`, a repozytorium (Tyfytyfy/MLAgents) jest
   publiczne. Klucze z tej historii trzeba unieważnić.

## 2. Jak sprawdzamy, czy akcja Thompsona została wykonana

**To nie jest diff z gita.** `GitTracker` (`experiments/lib/git_tracker.py`) to pozostałość po starszych skryptach
i w WorldCIST nie jest używany. Porównanie robi deterministyczna funkcja bez LLM,
`executed_actions(lider, nowy_kod)` w `mlagents/control/strategy_contract.py`:

- **Z czym porównujemy:** z kodem **lidera**, czyli najlepszego dotąd potoku, a nie z poprzednią wersją. Po słabej
  rundzie generator zwykle wraca do lidera, więc porównanie z poprzednią wersją pokazywałoby zmiany, których nie było.
- **Co porównujemy:** dla obu wersji kodu funkcja `components()` wyciąga regexami „składniki” potoku:

  | Pole | Co wykrywa | Akcja |
  |---|---|---|
  | skaler | StandardScaler, MinMaxScaler, RobustScaler… | skalowanie |
  | koder | OneHotEncoder, OrdinalEncoder, TargetEncoder… | kodowanie |
  | sampler | SMOTE, class_weight, RandomOverSampler… | balansowanie klas |
  | selekcja | SelectKBest, RFE, PCA…, także ręczne `drop(columns=[…])` | selekcja cech |
  | model | klasy klasyfikatorów | zmiana algorytmu |
  | cechy | nowe kolumny `X['nazwa'] = …` | nowe cechy |
  | decyzja | CalibratedClassifierCV, progi, `argmax` | reguła decyzyjna |
  | zespół | Voting/Stacking/Bagging | ensemble |

  Jeśli zbiór wykrytych klas w danym polu się zmienił, akcja przypisana do tego pola została wykonana.
- **Hiperparametry:** porównujemy znormalizowany tekst sekcji `HYPERPARAMETERS` i `ALGORITHM_SELECTION` (bez
  komentarzy i białych znaków). Jeśli tekst się zmienił, a model został ten sam, wykonano strojenie hiperparametrów.
- **Zgodność:** runda jest „zgodna”, gdy zamówiona akcja jest w zbiorze wykonanych. Liczy się ostatnia wersja kodu
  w rundzie (po naprawach debuggera).
- **Zapis:** każda generacja ma rekord w `compliance_log.jsonl` przebiegu: zamówiona akcja, zbiór wykonanych akcji,
  zgodność, czy nic się nie zmieniło, czy kod jest identyczny z poprzednim, odcisk konfiguracji.
- **W tym badaniu kontrakt był tylko mierzony.** Tryb wymuszania (`enforce_contract`) i tryb ścisły („wolno zmienić
  tylko zamówione pole”, `STRICT_ALLOWED`) były wyłączone, więc niezgodność nie powodowała ponownej generacji.

### Ograniczenia tego sprawdzenia

- Rozpoznawanie opiera się na regexach. Ręcznie napisany składnik o niestandardowej nazwie może zostać przeoczony.
  Wzorce poszerzono 27.10.2026 po wykryciu fałszywych negatywów przy selekcji cech (ręczne `drop`) i regule
  decyzyjnej (własne klasy z `argmax`). Przy regule decyzyjnej znaczniki są nadal słabe: zmiana samych wag przy
  tej samej regule może zostać niezauważona.
- Sprawdzenie mówi, **czy** zmienił się właściwy składnik, a nie czy zmiana ma sens ani czy kod potem działał.
- Porównanie z liderem oznacza, że zmiana „wróciłem do lidera i zmieniłem X” liczy się jako X, a nie jako pełna
  różnica względem poprzedniej rundy.

## 3. Wyniki starego detektora (regex): czy zmieniono to, o co prosił Thompson

> Te liczby są poprawione w części 5 (nowy detektor i ślepa ocena): czystych wykonań jest około 52%, a nie 29%.

Iteracje 1–7, ostatnia wersja kodu w rundzie, tylko rundy z liderem (1628 rund z 285 przebiegów; North na
foldzie 1 z powtórki po poprawce parsera).

| Co się stało | Rundy | Udział |
|---|---|---|
| zmieniona **tylko** zamówiona część | 477 | **29%** |
| zmieniona zamówiona część **i coś jeszcze** | 825 | **51%** |
| zmienione coś innego, zamówiona część nie | 272 | 17% |
| nic się nie zmieniło | 54 | 3% |

- Zgodność w szerokim sensie (zamówiona akcja zaszła) to 29% + 51% = **80%**, tak jak w `wyniki_podsumowanie.md`.
- **Tylko 29% rund to czysta realizacja jednej akcji.** W połowie rund wykonawca robi to, o co go poproszono, i przy
  okazji zmienia jeszcze coś (najczęściej jedną dodatkową rzecz: 652 z 825 przypadków, dwie: 134, trzy lub
  więcej: 39).
- Najczęstsze pomyłki, gdy zamówiona część się nie zmieniła (zamówiono → zrobiono):

  | Zamówiono | Zrobiono zamiast tego | Rundy |
  |---|---|---|
  | reguła decyzyjna | strojenie hiperparametrów | 74 |
  | strojenie hiperparametrów | zmiana algorytmu | 36 |
  | zmiana algorytmu | strojenie hiperparametrów | 33 |
  | ensemble | strojenie hiperparametrów | 29 |
  | reguła decyzyjna | selekcja cech | 16 |
  | strojenie hiperparametrów | ensemble | 15 |
  | skalowanie | strojenie hiperparametrów | 14 |
  | kodowanie | nowe cechy | 13 |

- Według wykonawcy:

  | Wykonawca | Tylko zamówiona | Zamówiona + inne | Coś innego | Nic |
  |---|---|---|---|---|
  | Qwen3.8 (myśl.) | 33% | 49% | 15% | 3% |
  | Qwen3.8 | 30% | 53% | 15% | 2% |
  | Devstral | 33% | 43% | 18% | 5% |
  | Qwen3.5-9B (myśl.) | 28% | 55% | 13% | 4% |
  | North | 20% | 55% | 22% | 3% |

### Co to znaczy dla Thompsona

- Thompson przypisuje nagrodę (czy accuracy wzrosła) **zamówionej** akcji. W 51% rund zmieniono jednak więcej niż
  jedną rzecz, a w 17% w ogóle co innego. W około 68% rund nagroda idzie więc na konto akcji, która nie była
  jedyną (albo w ogóle nie była) przyczyną zmiany wyniku. Uczenie sterownika jest przez to „zaszumione”.
- To tłumaczy, dlaczego różnice między ramionami są małe (część 12 w `wyniki_podsumowanie.md`) i jest argumentem za
  trybem ścisłym albo wymuszaniem kontraktu w kolejnych badaniach sterownika. Jest to ważne w doktoracie: twierdzenie
  o zbieżności zakłada, że ramię to faktycznie wykonana akcja.
- Dla WorldCIST to wynik poboczny: wszystkie modele podobnie realizują polecenia (jak przy planie), a „czystość”
  wykonania nie zależy wyraźnie od siły modelu, poza Northem, który najczęściej robi coś innego.

## 4. Weryfikacja sprawdzania: prawdziwe diffy

Regexowe sprawdzanie to jedna metoda. Żeby zobaczyć, czy się nie myli, porównaliśmy je z prawdziwymi diffami kodu.

**Krok 1: odtworzenie.** Dla każdej z 1628 rund odtworzyliśmy z plików kod lidera (najlepsza accuracy wśród udanych
prób przed tą rundą, jak w pętli) i nowy kod, a potem ponownie uruchomiliśmy `executed_actions`. Wynik zgodny z logiem
w **1628 z 1628** rund, więc pliki i logi do siebie pasują.

**Krok 2: diff tekstowy sekcji.** Dla każdej rundy sprawdziliśmy, które sekcje skryptu (między znacznikami) zmieniły się
po usunięciu komentarzy i białych znaków:

| Kategoria wg regexu | Rundy | 0 zmienionych sekcji | 1 sekcja | 2 sekcje | 3+ sekcje |
|---|---|---|---|---|---|
| tylko zamówiona | 477 | 2 | 130 | 256 | 89 |
| zamówiona + inne | 825 | 1 | 82 | 496 | 246 |
| coś innego | 272 | 3 | 47 | 106 | 116 |
| nic | 54 | 35 | 12 | 4 | 3 |

Druga zmieniona sekcja to najczęściej IMPORTS (nowa klasa wymaga importu). W 19 z 54 rund „nic” tekst jednak się
zmienił, czyli regex mógł coś przeoczyć.

**Krok 3: 30 wylosowanych rund przeczytanych na oko** (wszystkie diffy z oceną: `weryfikacja_akcji_probka.md` (ten folder)):

| Kategoria wg regexu | Próbka | Zamówiona akcja naprawdę wykonana | Uwagi |
|---|---|---|---|
| tylko zamówiona | 8 | 8 z 8 | w 1 przypadku przeoczona dodatkowa zmiana (zniknął skaler) |
| zamówiona + inne | 8 | 8 z 8 | w 3 przypadkach „inna” zmiana to fałszywy alarm, w 1 wątpliwa |
| coś innego | 8 | **5 z 8** wykonana mimo oceny regexu, 1 nie, 2 niejasne | 5 błędów regexu |
| nic | 6 | 3 poprawnie, 2 prawdopodobnie wykonana, 1 niejasna | |

### Wnioski

1. **Regex myli się w kategorii „nie zrobiono”.** Gdy mówi „zrobiono”, ma rację (16 z 16). Gdy mówi „nie zrobiono”, w
   mniej więcej połowie tej próbki się myli (7 z 14). Uwaga: próbka była losowana po równo z każdej kategorii, więc nie
   wolno z niej wnioskować o ogólnej zgodności. Wcześniejszy szacunek „85–90%” był błędny; rzetelna liczba z losowej
   próbki jest w części 5 (około 79%).
2. **Regex zawyża „zmiany przy okazji”.** Część z 51% „zamówiona + inne” to fałszywe alarmy. Odsetek czystych wykonań
   jest wyższy niż 29%, ale dodatkowe zmiany są częste naprawdę (np. kodowanie, SMOTE, usunięty skaler).
3. **Znalezione błędy detektora** (`mlagents/control/strategy_contract.py`):
   - **brak CatBoostClassifier** na liście modeli: zmiana na CatBoost nie jest widziana jako zmiana algorytmu;
   - **nazwy klas liczone w całym pliku**, także w importach i wewnątrz innych składników: ExtraTrees w `SelectFromModel`
     liczy się jako nowy model, a import wielu klas jako zmiana algorytmu i ensemble;
   - **`executed_actions` nie porównuje składu zespołu**: nowy członek w istniejącym StackingClassifier nie jest
     uznawany za ensemble (`check_contract` robi to przez `element_signature`, ale log zgodności z tego nie korzysta);
   - **RandomizedSearchCV / GridSearchCV / Optuna** (pole `tuning`) nie są przypisane do strojenia hiperparametrów;
   - **reguła decyzyjna** pisana jako własne opakowanie z progami bez `argmax` nie jest rozpoznawana;
   - **zmiana parametrów tej samej klasy** (np. `max_categories` w OneHotEncoder, inny `strategy` imputera) jest
     niewidoczna, bo porównywane są tylko nazwy klas.
4. **Co dalej:** detektor na drzewie składni zamiast regexów, ocena na losowej, ślepo ocenionej próbce. Zrobione, wyniki
   w części 5.

## 5. Nowy detektor na drzewie składni (AST) i jego ocena

**Co zmieniono** (`mlagents/control/action_detector.py`, testy `tests/test_action_detector.py`):

- liczone są tylko klasy faktycznie **tworzone** w kodzie (wywołania), więc importy nie mają znaczenia;
- każde wywołanie ma **rolę** wynikającą z tego, w czym siedzi (model końcowy, składnik selektora, sampler, członek
  zespołu), także przez zmienne (`et = ExtraTrees(); SelectFromModel(et)`);
- model to każda klasa kończąca się na `Classifier` oraz lista typowych (SVC, LogisticRegression…), więc CatBoost
  i podobne są rozpoznawane;
- zespół porównujemy po **składzie członków**; zmiana samych parametrów członków to strojenie;
- RandomizedSearchCV, GridSearchCV, Optuna i słownik przestrzeni parametrów należą do **strojenia**;
- **własne klasy** (z bazami sklearn albo z metodami fit/transform/predict) rozpoznajemy po treści i nazwie: koder,
  transformator cech, opakowanie z progami (reguła decyzyjna), zespół;
- podpis składnika to klasa **plus znormalizowane argumenty** (bez `random_state`, `n_jobs` itp.), więc zmiana
  parametrów tej samej klasy jest widoczna;
- `class_weight`, `scale_pos_weight` i podobne należą do balansowania klas, a nie do strojenia;
- nowe kolumny i przekształcenia istniejących kolumn (`X['a'] = np.log1p(X['a'])`) to inżynieria cech;
- zakodowanie samej etykiety `y` (LabelEncoder) nie jest kodowaniem cech.

**Jak oceniono.** 100 rund wylosowanych zwykłym losowaniem z 1628, z wyłączeniem 36 rund oglądanych przy budowie
detektora (żeby nie oceniać na danych, na których go poprawialiśmy). Diffy ocenili dwaj niezależni agenci (po 50 rund),
którzy widzieli tylko diff, zamówioną akcję i definicje 9 akcji, a nie wynik żadnego detektora. 2 rundy uznali za
niejasne. Skrypt: `experiments/detector/evaluate_blind.py`, wynik: `par_automation/dane/ocena_detektorow.json`.

| | Regex (stary) | AST (nowy) |
|---|---|---|
| Czy zamówiona akcja wykonana: trafność | 87% | **97%** |
| — fałszywe „zrobiono” | 8 | 2 |
| — fałszywe „nie zrobiono” | 5 | 1 |
| Cały zbiór wykonanych akcji identyczny z oceną | 30% | **80%** |
| Zgodność według detektora | 82% | 80% |
| Zgodność według ocen (prawda) | 79% | 79% |

Precyzja / czułość dla każdej akcji (regex → AST):

| Akcja | Precyzja | Czułość |
|---|---|---|
| strojenie hiperparametrów | 0,24 → **0,79** | 0,91 → 1,00 |
| zmiana algorytmu | 0,37 → **0,88** | 0,71 → 1,00 |
| ensemble | 0,71 → 1,00 | 0,91 → 1,00 |
| selekcja cech | 0,76 → 0,87 | 0,93 → 0,93 |
| nowe cechy | 1,00 → 0,85 | 0,85 → 0,85 |
| skalowanie | 0,56 → 0,82 | 0,42 → 0,75 |
| kodowanie | 0,50 → 1,00 | 0,18 → **0,73** |
| balansowanie klas | 0,96 → 0,90 | 0,81 → 1,00 |
| reguła decyzyjna | 1,00 → 0,91 | 0,70 → 1,00 |

**Wniosek:** AST jest znacznie dokładniejszy. Najbardziej poprawił się w zmianie algorytmu, strojeniu i kodowaniu.
Lekko gorzej wypada przy nowych cechach (precyzja 0,85), bo liczy też przekształcenia kolumn, których oceniający nie
zawsze uznawali za akcję.

**Ważna poprawka:** ogólna zgodność według ślepych ocen to **około 79%**, czyli tyle, ile mówił stary regex (80%).
Jego błędy w obie strony się znosiły. Mój wcześniejszy szacunek 85–90% z warstwowej próbki 30 rund był błędny.
Natomiast „tylko zamówiona” według ocen to 51 z 98 rund (**52%**), a nie 29% jak u regexu. AST podaje 52%.

### Wyniki nowego detektora na wszystkich rundach

1612 rund (16 rund z kodem, którego nie da się sparsować, pominięte):

| Co się stało | Regex | AST |
|---|---|---|
| tylko zamówiona część | 29% | **53%** |
| zamówiona + coś jeszcze | 51% | 28% |
| coś innego | 17% | 12% |
| nic się nie zmieniło | 3% | 7% |
| **zamówiona wykonana (razem)** | **80%** | **81%** |

Według wykonawcy (AST):

| Wykonawca | Rundy | Tylko zamówiona | Zamówiona + inne | Coś innego | Nic | Wykonana |
|---|---|---|---|---|---|---|
| Qwen3.8 (myśl.) | 392 | 57% | 24% | 13% | 5% | 82% |
| Qwen3.8 | 392 | 60% | 24% | 10% | 6% | 84% |
| Devstral | 337 | 55% | 26% | 10% | 8% | 82% |
| North | 284 | 39% | 37% | 15% | 9% | 76% |
| Qwen3.5-9B (myśl.) | 207 | 45% | 35% | 13% | 8% | 80% |

Według akcji (AST):

| Akcja | Rundy | Wykonana | Tylko ona |
|---|---|---|---|
| selekcja cech | 220 | 89% | 60% |
| nowe cechy | 218 | 91% | 66% |
| strojenie hiperparametrów | 215 | 80% | 50% |
| reguła decyzyjna | 200 | 70% | 52% |
| ensemble | 200 | 80% | 68% |
| zmiana algorytmu | 182 | 84% | 17% |
| balansowanie klas | 154 | 86% | 62% |
| kodowanie | 117 | 60% | 37% |
| skalowanie | 106 | 78% | 59% |

- Zmiana algorytmu prawie zawsze pociąga coś jeszcze (tylko 17% czystych), bo nowy model często przychodzi z innym
  balansowaniem klas albo bez dotychczasowego skalera.
- Najczęstsze pomyłki: zamiast kodowania zmiana inżynierii cech (23), zamiast reguły decyzyjnej strojenie (21).

### Co to znaczy dla Thompsona

Nagroda trafia do ramienia, które nie było jedyną przyczyną zmiany, w około **40% rund** (28% „zamówiona + inne” i 12%
„coś innego”), a nie w 68%, jak wynikało z regexu. Problem jest więc realny, ale około dwa razy mniejszy, niż się
wydawało. Argument za trybem ścisłym albo wymuszaniem kontraktu w badaniach sterownika pozostaje.

### Druga, niezależna ocena (2.12.2026)

Te same 100 rund ocenili ponownie dwaj nowi agenci (bez dostępu do pierwszych ocen i wyników detektorów).
Skrypt: `experiments/detector/rater_agreement.py`, wynik: `par_automation/dane/zgodnosc_oceniajacych.json`.

| | Wynik |
|---|---|
| Rundy rozstrzygnięte przez obie oceny | 98 |
| Zgodność „zamówiona wykonana” | 98 z 98, κ = 1,00 |
| Zgodność „czysto” (tylko zamówiona) | 98 z 98, κ = 1,00 |
| Identyczny zbiór wykonanych akcji | 96% |
| Trafność detektora AST wobec oceny 1 / oceny 2 | 97% [91–99%] / 96% [90–98%] (przedziały Wilsona) |
| Trafność regexu wobec oceny 1 / oceny 2 | 87% [79–92%] / 86% [78–91%] |

**Uwaga:** obie oceny wykonały agenty tego samego modelu językowego. Pełna zgodność pokazuje, że ocena jest
powtarzalna i że definicje akcji są jednoznaczne, ale **nie** dowodzi trafności: wspólne skrzywienie modelu dałoby
taką samą zgodność. Do artykułu pomiarowego potrzebna jest ocena człowieka (choćby na podpróbce, np. 30 rund) albo
oceniający z innej rodziny modeli.

### Ograniczenia oceny

- Oceniały agenty LLM tego samego modelu; ich zgodność jest pełna (wyżej), ale trafność wobec człowieka nieznana.
- Diffy dłuższe niż 150 linii były ucinane (2 rundy niejasne).
- Detektor nie sprawdza, czy zmiana ma sens ani czy kod potem zadziałał.

## 6. Pliki

- Porównanie: `mlagents/control/strategy_contract.py` (`components`, `executed_actions`, `check_contract`),
  zapis: `mlagents/control/compliance_log.py`, wywołanie: `mlagents/agents/code_execution_agent.py`.
- Surowe logi: na serwerze GPU, `~/MLAgents/results/worldcist/{main,main_north2}/loops/<planista>/<wykonawca>/r0_d0/<zbiór>/compliance_log.jsonl`,
  obok każda wersja kodu `code_<iteracja>_<rewizja>.py`.
- Wyliczenia: `par_automation/dane/dodatkowe_analizy_1-12.txt`.
- Nowy detektor: `mlagents/control/action_detector.py`, testy `tests/test_action_detector.py`, ocena
  `experiments/detector/evaluate_blind.py`.
- Ślepa próbka: diffy `par_automation/dane/blind_A.md`, `blind_B.md`, oceny `blind_A_labels.jsonl`,
  `blind_B_labels.jsonl`, klucz `slepa_probka_klucz.json`, wynik `ocena_detektorow.json`; wyniki AST dla wszystkich
  rund `detektor_ast_rundy.json` (wszystko w `par_automation/dane/`).
