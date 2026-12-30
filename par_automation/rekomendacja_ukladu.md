# Rekomendacja: układ artykułu do PAR

2.12.2026. Dokument do konsultacji. Opiera się na planie analizy w wersji 1 (`plan_analizy.md`) i na recenzji tego
planu. Po akceptacji powstanie plan w wersji 2, zapisany przed liczeniem.

## 1. Problem z planem w wersji 1

1. **Powtórzenie WorldCIST.** Trzy z sześciu hipotez są już wnioskami tekstu WorldCIST:
   - „naprawa ważniejsza od pierwszej próby” (H1) jest w abstrakcie i w RQ2;
   - „planista liczy się tylko przez porażkę planu” (H3) to RQ2;
   - „myślenie nie pomaga” (H4) to RQ3.

   Wynik H1 da się nawet wyliczyć z opublikowanej tabeli wykonawców. Recenzent PAR, który zna pracę konferencyjną,
   może to uznać za publikację nadmiarową (COPE).
2. **Testy nie mogą wyjść istotne.** Przy 6 zbiorach permutacja znaków daje najmniejsze p = 1/32. Korekta Holma na
   5 testach wymaga w pierwszym kroku p ≤ 0,01.
3. **Jedna hipoteza jest wadliwa z konstrukcji.** Zysk rundy liczony względem bieżącego rekordu maleje z numerem
   rundy także przy czystym losowaniu (statystyka rekordów i regresja do średniej). Spadek nie dowodzi więc
   „nasycenia”.

## 2. Rekomendacja w jednym zdaniu

Artykuł o **niezawodności pętli jako układu automatyki i o wierności jej elementu wykonawczego (modelu językowego),
zmierzonej nowym przyrządem (detektorem)**. To, co już jest w WorldCIST, zostaje tylko jako krótkie odwołanie.

**Dlaczego to dobre dla PAR:**
- **Automatyka:** pętla wewnętrzna (naprawa) i zewnętrzna (sterownik Thompsona) to kaskada, a element wykonawczy
  o wierności poniżej 1 to klasyczne pojęcie sterowania. W IFAC 2025 wierność wykonania była tylko założeniem
  („high-fidelity actuation”), a teraz ją mierzymy.
- **Pomiary:** detektor jest przyrządem z walidacją (trafność, zgodność oceniających, przedziały), a test wycieku
  i parser to elementy systemu pomiarowego.
- **Nowość:** liczby o wierności wykonawcy (około 81% wykonanych akcji, około 53% czystych) i o skażeniu nagrody
  sterownika (około 40% rund) nie występują w tekście WorldCIST.

**Tytuł roboczy** (do 80 znaków):
- PL: „Niezawodność pętli agentowej AutoML i wierność wykonawcy językowego” (67 znaków)
- EN: „Reliability of an agentic AutoML loop and fidelity of its LLM actuator” (70 znaków)

## 3. Proponowany układ

| Sekcja | Treść | Znaki (szacunek) |
|---|---|---|
| Tytuł, streszczenia, słowa kluczowe PL i EN | wymogi PAR | 3 500 |
| 1. Wprowadzenie | pętla agentowa jako układ automatyki; pytanie o niezawodność i wierność wykonania | 4 000 |
| 2. Układ i dane | pętla, kaskada naprawa–sterownik, dane z pracy konferencyjnej (analiza wtórna, odwołanie) | 4 500 |
| 3. System pomiarowy | detektor AST, ocena odniesienia i zgodność oceniających, test wycieku z kontrolą dodatnią, parser, powtarzalność przebiegu | 7 500 |
| 4. Niezawodność: awaria i powrót | model Markowa rund, krzywa powrotu w próbach, rozkład luki naprawy (P1), brak pogorszenia w rundach (P2) | 8 500 |
| 5. Wierność elementu wykonawczego i nagroda sterownika | wykonanie akcji według akcji i wykonawcy (P4), rekordy wobec losowania (P3), skażenie nagrody i jego skutek dla sterownika (symulacja offline) | 7 500 |
| 6. Dyskusja, ograniczenia | w tym jeden akapit: planista, koszt i myślenie z odwołaniem do pracy konferencyjnej | 3 500 |
| 7. Wnioski | | 1 500 |
| **Razem** | | **około 40 500** (do przycięcia o kilka procent) |

## 4. Hipotezy potwierdzające (rodzina Holma: 4 testy)

Wszystkie cztery testy permutują na poziomie przebiegów **w obrębie zbioru**. Zbiór zostaje warstwą, a najmniejsze
osiągalne p jest rzędu 1/10 000 (zapisane w planie w wersji 2), więc Holm ma sens. Jako analizę wrażliwości liczymy
też wersję na poziomie zbiorów (6 jednostek, opisowo).

| Id | Hipoteza | Miara i test | Status |
|---|---|---|---|
| **P1** | Słabsi wykonawcy naprawiają gorzej **tę samą klasę porażki**; skład klas porażek wyjaśnia mniejszą część luki naprawy | rozkład luki naprawy (Qwen3.8 wobec pozostałych) na „skład klas” i „naprawę w klasie” (standaryzacja bezpośrednia, pierwsza porażka w rundzie); test składowej „w klasie” permutacją etykiet wykonawców w obrębie zbioru | nowa (naprawa w podziale na klasy nie była liczona); taksonomia klas zdefiniowana po obejrzeniu danych, co ujawniamy |
| **P2** | Niezawodność **nie pogarsza się** w kolejnych rundach przebiegu | nachylenie odsetka działających rund w rundach 1–7; test braku pogorszenia z marginesem δ = 1 pp na rundę (H0: nachylenie ≤ −δ); wersje z duplikatami i bez, w podziale na stan „z liderem” i „bez lidera” | nowa |
| **P3** | Pętla **uczy się**: rekordy accuracy pojawiają się w innych rundach niż przy wymienialnych losowaniach | liczba i pozycje rekordów w przebiegu wobec rozkładu przy permutacji kolejności rund w przebiegu | nowa; zastępuje wadliwą H6 |
| **P4** | Wierność elementu wykonawczego (wykonanie zamówionej akcji, detektor AST) **zależy od akcji** | rozstęp odsetka wykonania między akcjami, permutacja etykiet akcji w obrębie wykonawcy i zbioru | nowa wobec WorldCIST; ogólne liczby (81% i 53%) widzieliśmy przy budowie detektora, rozkład na akcje również (opisowo), co ujawniamy |

## 5. Opisowo (bez testów albo z p oznaczonym jako eksploracyjne)

- **Model Markowa rund** dla każdego wykonawcy: intensywność uszkodzeń b = P(działa → nie działa), intensywność
  powrotu a = P(nie działa → działa), dostępność A = a/(a+b) porównana z obserwowanym odsetkiem działających rund.
  Ujmuje zależność rund w przebiegu i daje pojęcia niezawodności (MTBF, MTTR w rundach).
- **Krzywa powrotu w próbach** w obrębie rundy, z cenzurą na 3 próbach: czy trzecia próba coś daje.
- **Skażenie nagrody i jego skutek:** w ilu rundach nagroda Thompsona trafia do akcji niewykonanej albo nie jedynej
  (około 40%). Symulacja offline na zapisanych rundach: jak zmieniłby się rozkład a posteriori sterownika przy
  nagrodzie przypisanej tylko rundom czystym albo rozdzielonej na faktycznie wykonane akcje. Tanio, bez GPU, i wiąże
  się z doktoratem (twierdzenie o zbieżności zakłada, że ramię = wykonana akcja).
- **Planista, koszt, myślenie:** jeden akapit w dyskusji, „zgodne z [praca konferencyjna]”. Koszt w tokenach,
  nie w minutach (GPU był współdzielony).

## 6. System pomiarowy: co trzeba dodać

| Element | Stan | Do zrobienia |
|---|---|---|
| Detektor: trafność | 97% na 98 rundach (regex 87%) | podać przedziały Wilsona (około 91–99%); precyzja i czułość dla akcji z przedziałami |
| Ocena odniesienia | jedna ocena agenta na rundę | **druga, niezależna ocena tych samych 100 rund przez innych agentów (w toku)**, κ Cohena dla „wykonana” i „czysto”; w tekście „ocena odniesienia”, nie „prawda” |
| Test wycieku | wykrył 6 potoków, czułość nieznana | 20–50 potoków z celowo wstrzykniętym wyciekiem różnych typów, uruchomionych bez LLM (CPU, kilka godzin) |
| Parser | zmiana parsera zmieniła wynik jednego modelu (3% → 17%) | opisać jako analizę systemu pomiarowego |
| Powtarzalność przebiegu | niemierzona | **36 przebiegów** (Qwen3.8-27B i North-Mini-Code na przekątnej, 6 zbiorów, fold 1, 3 nowe ziarna; ten sam zamrożony plan): uruchomienie, gdy wróci połączenie z serwerem; rozdziela zmienność przebiegu od różnic między wykonawcami |
| Zgodność między foldami | Kendall τ, opublikowane w WorldCIST | nazwać „zgodnością rankingu między podziałami danych”, nie powtarzalnością |

## 7. Decyzje analityczne do zamrożenia w planie w wersji 2

- Runda z samym duplikatem: w mianowniku jak w WorldCIST (nie jest działająca), z analizą wrażliwości bez niej.
- Runda 0 (kod z planu, inny prompt): wyłączona z P2 i P3, opisana osobno.
- Przebiegi z nieudanym planem (3 plany North): wyłączone z części 4 i 5.
- North na foldzie 1: analiza główna z powtórki po poprawce parsera, wrażliwość na starych przebiegach dla P1–P4.
- Warstwy z zerem porażek danej klasy: pomijane w P1, ich liczba raportowana.
- Liczby widziane wcześniej (w WorldCIST albo przy budowie detektora) oznaczone w tabelach kolumną „status”.

## 8. Ryzyka i sprawy formalne

- **Ujawnienie pracy konferencyjnej:** w liście do redakcji napisać, że dane pochodzą z eksperymentu zgłoszonego na
  WorldCIST'27, które wyniki się pokrywają (żadne z P1–P4) i czym ta praca się różni. Przy recenzji podwójnie
  anonimowej cytować ją w trzeciej osobie. Nie powtarzać tabel ani rysunków z WorldCIST (prawa ma Springer).
- **Dopasowanie tematu:** przed wysłaniem krótko zapytać redakcję (nauka@par.pl), czy temat „model językowy w pętli
  sterowania” mieści się w profilu.
- **Informacja o AI:** musi obejmować także użycie agentów LLM jako oceniających przy walidacji detektora.
- **Przewaga Qwen3.8 może być dopasowaniem obudowy** (strojonej na Qwenie), a nie cechą modelu: wpisać do „czego
  nie twierdzimy”.
- **Literatura:** naprawa kodu przez model (Olausson i in., ICLR 2024, arXiv:2306.09896), niezawodność przy
  powtórzeniach (Yao i in., τ-bench, ICLR 2025, arXiv:2406.12045), pojęcia niezawodności (Avižienis i in., IEEE TDSC
  1(1), 2004, doi:10.1109/TDSC.2004.2). Nie przedstawiać „naprawa ważniejsza niż pierwsza próba” jako odkrycia.

## 9. Do decyzji przy konsultacji

1. Czy akceptujemy przesunięcie akcentu z „naprawy i kosztu” na „niezawodność i wierność wykonawcy”?
2. Czy rodzina potwierdzająca P1–P4 jest dobra, czy któraś hipoteza ma wypaść albo wejść?
3. Czy test wycieku z kontrolą dodatnią robimy (kilka godzin CPU)?
4. Tytuł.
