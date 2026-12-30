# Plan analizy: artykuł do PAR

**Wersja 1, 2.12.2026, zapisana przed liczeniem wyników tego artykułu.** Zmiany tylko jako datowane wpisy w części 8.

## 1. Ujęcie

**Tytuł roboczy:** „Niezawodność pętli agentowej automatyzującej budowę klasyfikatorów: rola naprawy błędów i koszt
przebiegu” (do skrócenia do 80 znaków; wersja angielska obowiązkowa).

**Typ pracy:** analiza wtórna materiału zebranego w eksperymencie opisanym w pracy konferencyjnej (WorldCIST'27,
krzyżowanie planista × wykonawca). Hipotezy są nowe i sformułowane dla tego artykułu. Tak to nazywamy w tekście.

**Uczciwość wobec tego, co już widzieliśmy:** część wielkości opisowych (odsetek działających rund, odsetek naprawy,
koszt w minutach, zgodność akcji) była już policzona przy WorldCIST i przy budowie detektora. Hipotezy dotyczą
zależności, których jeszcze nie testowaliśmy. Gdzie hipoteza opiera się na liczbie już widzianej, oznaczamy ją jako
eksploracyjną.

**Profil czasopisma:**
- **Automatyka:** pętla to układ ze sprzężeniem zwrotnym. Obiektem jest wykonanie kodu, elementem wykonawczym model
  językowy, czujnikiem walidacja, a sterownikiem reguła Thompsona. Naprawa błędu to zdolność układu do powrotu do stanu
  poprawnego.
- **Pomiary:** zgodność kodu z planem, wykonanie akcji sterownika (detektor AST) i test wycieku to metody pomiarowe.
  Wrażliwość na parser to analiza systemu pomiarowego, a powtarzalność między foldami to powtarzalność pomiaru.

## 2. Dane

Przebiegi pętli z eksperymentu WorldCIST: 5 konfiguracji modeli (Qwen3.8-27B z myśleniem i bez, Devstral-Small-2,
North-Mini-Code-1.0, Qwen3.5-9B z myśleniem), 25 par planista × wykonawca, 6 zbiorów OpenML-CC18, 2 foldy holdoutu,
8 rund na przebieg: 300 przebiegów (analiza główna `main_merged`: North na foldzie 1 z powtórki po poprawce parsera).
Kontrole bez LLM: 120 przebiegów po 1 rundzie.

Źródła na serwerze (`~/MLAgents/results/worldcist/main_merged` i katalogi przebiegów):
`loops.jsonl` (próby wykonania z kategorią i iteracją), `trial_log.jsonl` (accuracy każdej udanej próby),
`strategy_log.jsonl` (decyzje sterownika, nagroda, stan), `compliance_log.jsonl` i pliki `code_*.py` (detektor),
`events.jsonl` (tokeny, czas, wywołania), `holdout_*.jsonl`, `baseline.json`.

**Jednostka wnioskowania:** zbiór danych (6). Foldy uśredniamy w zbiorze. Testy permutacyjne i bootstrap po zbiorach,
jak w WorldCIST.

## 3. Miary

| Miara | Definicja |
|---|---|
| runda działająca | w rundzie co najmniej jedno wykonanie nowego kodu dało wynik |
| p₁ | pierwsza próba w rundzie dała wynik |
| r (naprawa) | runda działająca mimo nieudanej pierwszej próby, wśród rund z nieudaną pierwszą próbą |
| czas powrotu | liczba prób od pierwszej porażki w rundzie do pierwszego wyniku (1 lub 2; brak powrotu oznaczamy osobno) |
| klasa porażki | kontrakt (brak kodu, brak sekcji), reguła obudowy (statyczny wyciek), wykonanie (wywrotka, nazwy, składnia, czas) |
| koszt | czas pętli i tokeny wejścia i wyjścia na przebieg i na przebieg z ocenionym potokiem |
| wykonanie akcji | detektor AST: zamówiona akcja wykonana; „czysto” = tylko ona |
| zysk rundy | przyrost accuracy walidacyjnej nowego kodu względem lidera |
| wynik bieżący, rekord | accuracy rundy i najlepsza dotąd |

## 4. Hipotezy i analizy

### A. Naprawa (główna część artykułu)

- **H1 (naprawa a pierwsza próba).** Różnice niezawodności między wykonawcami (odsetek działających rund) wynikają
  bardziej z różnic w naprawie r niż z różnic w pierwszej próbie p₁. Rozkład: niezawodność = p₁ + (1 − p₁)·r. Udział
  r i p₁ w rozrzucie między wykonawcami liczymy rozkładem Shapleya (dwa czynniki), przedział bootstrapowy po zbiorach.
  Potwierdzenie: udział r > 50% z dolną granicą przedziału > 50%.
- **H2 (naprawialność zależy od klasy porażki).** Prawdopodobieństwo naprawy w następnej próbie różni się między
  klasami porażki (kontrakt, reguła, wykonanie). Test: statystyka rozstępu odsetków naprawy między klasami, permutacja
  etykiet klas w obrębie zbioru i wykonawcy.
- **A3 (opisowo).** Czas powrotu i rozkład liczby prób w rundzie dla każdego wykonawcy; czy druga poprawka coś daje
  (odsetek naprawy w próbie 2 wobec próby 3).

### B. Planista (zakłócenie wejścia)

- **H3 (plan jako zakłócenie).** Po wyłączeniu nieudanych planów planista nie zmienia wykrywalnie niezawodności pętli
  (odsetek działających rund) ani odsetka naprawy. Raportujemy rozstęp planistów wobec rozkładu zerowego i moc;
  wynik nieistotny opisujemy jako „nie wykryto przy tej mocy”.
- **B2 (pomiar).** Zgodność kodu z planem jako metoda pomiarowa: poziom przypadku, nadwyżka, rozdzielczość
  (3 pola), ograniczenia. Odwołanie do WorldCIST, bez powtarzania wyniku jako nowego.

### C. Koszt i parametry modeli

- **H4 (myślenie kosztuje bez zysku niezawodności).** Przy tych samych wagach (Qwen3.8-27B) tryb myślenia zwiększa
  koszt przebiegu (tokeny wyjścia i czas) bez wykrywalnej poprawy niezawodności. Test: kontrast par z permutacją
  znaków po 6 zbiorach dla kosztu i dla niezawodności.
- **C2 (opisowo).** Koszt na przebieg z ocenionym potokiem a rozmiar modelu (9B, 24B, 27B, 30B MoE / 3B aktywnych),
  tryb myślenia i odsetek obciętych odpowiedzi; zestawienie niezawodność–koszt (front Pareto).

### D. Przebieg pętli w czasie

- **H5 (brak degradacji).** Niezawodność rund nie spada w kolejnych rundach przebiegu (kod rośnie, pętla nie traci
  zdolności do wykonania). Test: nachylenie odsetka działających rund względem numeru rundy, w obrębie wykonawcy,
  znak nachylenia po zbiorach (permutacja znaków). Hipoteza zerowa: nachylenie ≥ 0 nie jest odrzucana; raportujemy
  nachylenie z przedziałem.
- **H6 (nasycenie).** Zysk rundy maleje z numerem rundy (pętla zbliża się do nasycenia), a rekord rośnie coraz
  wolniej. Test: nachylenie średniego zysku rundy względem numeru rundy, permutacja znaków po zbiorach.
- **D3 (sterownik i element wykonawczy w czasie, opisowo).** Wybory sterownika w kolejnych rundach (rozkład akcji,
  nagroda), wykonanie akcji (detektor) w kolejnych rundach, odsetek rund, w których nagroda trafia do akcji
  niewykonanej albo nie jedynej.

### E. System pomiarowy (opisowo, jako część metod)

- Detektor AST: trafność na ślepej próbce 100 rund (97% wobec 87% regexu), precyzja i czułość dla akcji.
- Test wycieku: liczba wykrytych naruszeń i jego ograniczenia.
- Parser: zmiana systemu pomiarowego zmieniła wynik jednego modelu (3% → 17% na foldzie 1).
- Powtarzalność: zgodność rankingu wykonawców między foldami.

## 5. Korekta i moc

- Testy potwierdzające: H1, H2, H4, H5, H6. Korekta Holma na tej piątce.
- H3 opisowo (mała moc, jak w WorldCIST).
- Pozostałe opisowo, bez p albo z p oznaczonym jako eksploracyjne.
- Przed liczeniem testów: symulacja mocy dla H1 i H5 (`power.py` albo nowy skrypt), wpis w części 8.

## 6. Czego nie twierdzimy

Rankingu modeli przy nakładających się przedziałach; uogólnień poza 6 zbiorów, te modele i tę obudowę; że pętla jest
„stabilna” w sensie twierdzenia (to opis empiryczny, dowody są tematem osobnej pracy); przyczyny porażki modelu
(podajemy, gdzie się ujawnia).

## 7. Układ artykułu (do 40 000 znaków)

1. Wprowadzenie (pętla agentowa jako układ automatyki, pytanie o niezawodność).
2. System, dane i miary, skrótowo, z odwołaniem do pracy konferencyjnej i IFAC 2025; system pomiarowy (część E).
3. Wyniki: naprawa (A).
4. Wyniki: planista (B).
5. Wyniki: koszt i parametry modeli (C).
6. Wyniki: przebieg pętli w czasie (D).
7. Dyskusja i ograniczenia.
8. Wnioski.

Obowiązkowo: tytuł, streszczenie (150–200 słów, do 1500 znaków) i 5–8 słów kluczowych po polsku i angielsku,
informacja o użyciu AI, oświadczenie o wkładzie autorów i finansowaniu (`wymagania_PAR.md`).

## 8. Odstępstwa i zmiany

(brak)
