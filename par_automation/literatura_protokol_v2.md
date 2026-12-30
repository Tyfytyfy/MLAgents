# Literatura do protokołu (plan analizy v2, artykuł PAR)

6.12.2026. Każda pozycja sprawdzona w sieci (arXiv, Crossref, PMLR, strony wydawców). Pewność:
**W** = wysoka (identyfikator i dane bibliograficzne potwierdzone w źródle pierwotnym lub Crossref),
**Ś** = średnia (istnienie potwierdzone, jakiś szczegół, np. miejsce publikacji lub pisownia nazwiska, tylko
z wtórnego źródła). Pozycji nieznalezionych nie wpisywałem.

---

## 1. Bandyci przy niezgodności wykonania, skażonej lub źle przypisanej nagrodzie

**1.1 Della Penna N., Reid M. D., Balduzzi D.** *Compliance-Aware Bandits.* arXiv:1602.02852, 2016. [W]
Kluczowa pozycja. Opisuje trzy protokoły aktualizacji przy niezgodności: **Chosen** (nagroda do ramienia
wybranego, odpowiednik ITT), **Actual** (nagroda do faktycznie wykonanej akcji) i **Comply** (aktualizacja tylko
wtedy, gdy wykonano wybrane ramię). Pod Chosen zachowane są standardowe ograniczenia żalu, natomiast Actual
i Comply mogą mieć żal liniowy, bo zgodność i wynik mają wspólną przyczynę (*„Compliance and outcomes are often
confounded”*).
→ **Dla nas:** obecna pętla działa w trybie Chosen. Wymuszanie kontraktu z odrzucaniem kodu jest bliskie trybowi
Comply. Ramię z wymuszaniem może więc być *gorsze*, a nie lepsze, jeśli wierność LLM zależy od zbioru, akcji albo
trudności (P4 mówi, że zależy). Symulacja offline z przypisaniem „tylko rundy czyste” to dokładnie Comply, a
„rozdzielenie na wykonane akcje” to Actual. Trzeba to tak nazwać i powołać się na tę pracę.

**1.2 Stirn A., Jebara T.** *Thompson Sampling for Noncompliant Bandits.* arXiv:1812.00856, 2018 (rękopis,
cs.LG). [W]
Model stochastycznej niezgodności i warianty Thompsona dla niezgodności **obserwowanej** i **ukrytej**. Dowodzą, że
każda niezgodność w dwuramiennym bandycie Bernoulliego zwiększa istniejące ograniczenia żalu.
→ **Dla nas:** detektor AST zamienia niezgodność ukrytą w obserwowaną (z błędem pomiaru detektora). To jest
argument za tym, że przyrząd ma znaczenie dla sterowania, a nie tylko dla opisu. Wynik o wzroście żalu daje
teoretyczne uzasadnienie pojęcia „skażenie nagrody”.

**1.3 Kallus N.** *Instrument-Armed Bandits.* ALT 2018, PMLR 83:529–546; arXiv:1705.07377. [W]
Pociągnięcie ramienia jest tylko **instrumentem**, a zastosowane leczenie może być inne. Autor definiuje żal
względem ramion i względem leczeń oraz podaje algorytmy z żalem podliniowym.
→ **Dla nas:** to formalne ujęcie zależności „akcja zamówiona ≠ akcja wykonana”. Należy rozróżnić, czy sterownik ma
optymalizować *zamówienie* (ITT, efekt instrumentu), czy *wykonaną zmianę*. Wymuszanie kontraktu podnosi
„siłę instrumentu”, czyli wierność, ale nie usuwa niezgodności z innych rund.

**1.4 Hanna O., Karakas M., Yang L. F., Fragouli C.** *Learning for Bandits under Action Erasures.*
arXiv:2406.18072, 2024. [W] Kontynuacja: *Does Feedback Help in Bandits with Arm Erasures?* arXiv:2504.20894 (ISIT
2025). [Ś co do ISIT]
Akcja ulega wymazaniu z prawdopodobieństwem ε (wykonawca nie dostaje polecenia). Żal rośnie o czynnik
O(1/√(1−ε)), a dolne ograniczenie wynosi Ω(√(KT) + K/(1−ε)). Informacja zwrotna o wymazaniu nie poprawia rzędu żalu.
→ **Dla nas:** to najprostszy model „wykonawca nie wykonał akcji” (ok. 20% rund bez zamówionej akcji). Nie opisuje
jednak przypadku, w którym wykonano coś *innego*. U nas nagroda pochodzi z innej zmiany, a nie z braku zmiany,
więc jest to model optymistyczny.

**1.5 Lykouris T., Mirrokni V., Paes Leme R.** *Stochastic Bandits Robust to Adversarial Corruptions.* STOC 2018,
s. 114–122; arXiv:1803.09353. [W]
**1.6 Gupta A., Koren T., Talwar K.** *Better Algorithms for Stochastic Bandits with Adversarial Corruptions.* COLT
2019, PMLR 99:1562–1578; arXiv:1902.08647. [W]
Nagroda skażona łącznie o C. Degradacja liniowa w C jest nieunikniona (1.5), a 1.6 osiąga żal O(C) + żal
standardowy bez znajomości C.
→ **Dla nas:** to język do opisu skażenia: budżet skażenia C rośnie liniowo z liczbą rund (ok. 40% rund), więc
**gwarancje typu „żal o(T)” nie przenoszą się**. W tekście nie twierdzić, że Thompson „i tak zbiega”.

**1.7 Everitt T., Krakovna V., Orseau L., Legg S.** *Reinforcement Learning with a Corrupted Reward Channel.* IJCAI
2017, s. 4705–4713, doi:10.24963/ijcai.2017/656; arXiv:1705.08417 (wersja z M. Hutterem). [W]
Bez dodatkowej informacji skażony kanał nagrody jest nieidentyfikowalny. Pomaga redundancja źródeł nagrody
i randomizacja (kwantylizacja).
→ **Dla nas:** detektor jest takim dodatkowym źródłem informacji o kanale. To zdanie do dyskusji, bez testu.

**1.8 Cesa-Bianchi N., Gentile C., Mansour Y.** *Nonstochastic Bandits with Composite Anonymous Feedback.* COLT
2018, PMLR 75:750–773 (wersja czasopismowa: JMLR 23, 2022, z Cesarim i Colomboni). [W]
**1.9 Joulani P., György A., Szepesvári C.** *Online Learning under Delayed Feedback.* ICML 2013, PMLR
28(3):1453–1461; arXiv:1306.0686. [W]
→ **Dla nas:** to pokrewne przypadki nagrody przypisanej do niewłaściwej akcji albo rundy (zmiana z rundy t działa
dopiero, gdy zostaje liderem). Wystarczy jedno zdanie w przeglądzie. Nie są to modele naszego mechanizmu.

**1.10 Agrawal S., Goyal N.** *Near-Optimal Regret Bounds for Thompson Sampling.* J. ACM 64(5):30, 2017,
doi:10.1145/3088510. [W]
**1.11 Russo D., Van Roy B., Kazerouni A., Osband I., Wen Z.** *A Tutorial on Thompson Sampling.* Found. Trends
Mach. Learn. 11(1):1–96, 2018, doi:10.1561/2200000070. [W]
→ **Dla nas:** to źródła założenia, które łamiemy: obserwacja nagrody dotyczy *wybranego* ramienia i jest
warunkowo niezależna przy tym ramieniu. Warto je jawnie zapisać w protokole jako założenie A0.

---

## 2. LLM jako wykonawca: wierność poleceniom, samonaprawa, niezawodność, agentowe AutoML

**2.1 Olausson T. X., Inala J. P., Wang C., Gao J., Solar-Lezama A.** *Is Self-Repair a Silver Bullet for Code
Generation?* ICLR 2024; arXiv:2306.09896. [W, potwierdzone]
Po uwzględnieniu kosztu (pass@k przy równym budżecie próbek) zysk z samonaprawy jest mały, nierówny między zbiorami
i czasem żaden. Jakość informacji zwrotnej jest wąskim gardłem: lepszy model dający informację zwrotną pomaga
znacznie.
→ **Dla nas:** naprawę porównywać **przy równym budżecie** (prób lub tokenów), a nie tylko jako „r”. Dotyczy to też
ramienia z wymuszaniem kontraktu: do 2 dodatkowych generacji to koszt, który trzeba policzyć w tych samych
jednostkach.

**2.2 Huang J., Chen X., Mishra S., Zheng H. S., Yu A. W., Song X., Zhou D.** *Large Language Models Cannot
Self-Correct Reasoning Yet.* ICLR 2024; arXiv:2310.01798. [W]
Bez zewnętrznej informacji zwrotnej samokorekta nie pomaga, a nawet szkodzi.
→ **Dla nas:** wymuszanie kontraktu daje *zewnętrzną* informację (werdykt detektora), więc mieści się w warunkach,
w których korekta działa. Należy to zaznaczyć przy uzasadnieniu tego ramienia.

**2.3 Yao S., Shinn N., Razavi P., Narasimhan K.** *τ-bench: A Benchmark for Tool-Agent-User Interaction in
Real-World Domains.* ICLR 2025; arXiv:2406.12045. [W, potwierdzone]
Wprowadza **pass^k**: prawdopodobieństwo, że wszystkie k niezależnych prób zadania się udadzą (średnio po zadaniach).
Dla gpt-4o w domenie retail pass^8 < 25%.
→ **Dla nas:** to gotowa miara niezawodności przy powtórzeniach. W 36 przebiegach powtórzeniowych można raportować
pass^k na poziomie (zbiór, runda) obok pass@k.

**2.4 Zhou J., Lu T., Mishra S., Brahma S., Basu S., Luan Y., Zhou D., Hou L.** *Instruction-Following Evaluation
for Large Language Models (IFEval).* arXiv:2311.07911, 2023, doi:10.48550/arXiv.2311.07911. [W]
Polecenia **weryfikowalne automatycznie** zamiast oceny przez LLM. Autorzy wprost piszą, że auto-ocena przez LLM
jest potencjalnie stronnicza.
→ **Dla nas:** to wzorzec dla detektora AST: weryfikacja deterministyczna, a LLM tylko jako ocena odniesienia.

**2.5 Yan K., Guo H. i in.** *CodeIF: Benchmarking the Instruction-Following Capabilities of Large Language Models
for Code Generation.* arXiv:2502.19166 (ACL 2025 Industry). [W co do arXiv, Ś co do ACL]
Około 50 atomowych ograniczeń w 8 kategoriach, ocena binarna, miary CSR, SSR, RSR i CCSR.
→ **Dla nas:** to najbliższe pojęcie „wierności” w generacji kodu. Nasze „wykonana” i „czysto” odpowiadają
spełnieniu ograniczenia pozytywnego (zrób X) i negatywnego (nie rób nic poza X). Brak pracy, która mierzy to
drugie w pętli sterowania, to argument za nowością.

**2.6 Chan J. S. i in.** *MLE-bench: Evaluating Machine Learning Agents on Machine Learning Engineering.* ICLR 2025;
arXiv:2410.07095. [W]
Raportuje „made submission” i „valid submission” (o1-preview z AIDE: 98,4% i 82,8%, 16 ziaren) oraz pass@k
(medal: 16,9% przy pass@1 i 34,1% przy pass@8). Pisze też: *„All agents often failed to create valid
submissions”*.
→ **Dla nas:** to jedyna znana miara niezawodności w agentowym AutoML i jest na poziomie przebiegu. Nikt nie mierzy
niezawodności **na rundę** ani wierności akcji. Rozrzut między ziarnami raportują jako ±SE, co uzasadnia nasze
36 przebiegów powtórzeniowych.

**2.7 Jiang Z. i in.** *AIDE: AI-Driven Exploration in the Space of Code.* arXiv:2502.13138, 2025. [W]
Przeszukiwanie drzewa rozwiązań (kodu): węzły wadliwe są naprawiane, a sprawne ulepszane.
→ **Dla nas:** to najbliższy odpowiednik naszej pętli z naprawą. Wybór węzła jest heurystyczny, a nie bandycki,
a nagroda trafia do kodu, nie do „akcji”, więc problem skażenia nie istnieje z konstrukcji. To jest kontrast warty
jednego zdania.

**2.8 Li Z. i in.** *AutoKaggle: A Multi-Agent Framework for Autonomous Data Science Competitions.* ICLR 2025;
arXiv:2410.20424. [W]
Raportuje „valid submission rate” 0,85 i „completion rate”.
**2.9 Guo S., Deng C., Wen Y., Chen H., Chang Y., Wang J.** *DS-Agent: Automated Data Science by Empowering Large
Language Models with Case-Based Reasoning.* ICML 2024, PMLR 235:16813–16848; arXiv:2402.17453. [W]
Raportuje „success rate” (100% w fazie rozwoju z GPT-4) i „one pass rate”.
**2.10 Hollmann N., Müller S., Hutter F.** *Large Language Models for Automated Data Science: Introducing CAAFE for
Context-Aware Automated Feature Engineering.* NeurIPS 2023; arXiv:2305.03403. [W]
Kod cech generowany przez LLM jest odrzucany, gdy pogarsza walidację krzyżową.
→ **Dla nas (2.8–2.10):** niezawodność mierzy się tam jako binarny sukces przebiegu lub zgłoszenia. Brak dekompozycji
na klasy porażek i brak miary wierności wykonania. CAAFE stosuje „odrzuć i generuj ponownie” na podstawie wyniku,
a nie zgodności z poleceniem, co jest dobrym kontrastem dla ramienia z wymuszaniem kontraktu.

**2.11 Du G., Ahlawat A., Liu X., Wu J.** *A Framework for Assessing AI Agent Decisions and Outcomes in AutoML
Pipelines.* arXiv:2602.22442, 2026. [W]
Przegląd: żaden z badanych systemów agentowego AutoML nie raportuje miar na poziomie decyzji. Proponują agenta
oceniającego decyzje (F1 0,919 dla wadliwych decyzji).
→ **Dla nas:** bezpośrednio wspiera lukę „brak pomiaru wierności decyzji” i stanowi bliską konkurencję, którą trzeba
zacytować. U nich oceniającym jest LLM, a u nas detektor deterministyczny.

---

## 3. Metody

### 3a. Non-inferiority z marginesem
**3.1 Schuirmann D. J.** *A comparison of the Two One-Sided Tests procedure and the power approach for assessing the
equivalence of average bioavailability.* J. Pharmacokinet. Biopharm. 15(6):657–680, 1987,
doi:10.1007/BF01068419. [W]
**3.2 Wellek S.** *Testing Statistical Hypotheses of Equivalence and Noninferiority*, wyd. 2, Chapman & Hall/CRC,
2010, doi:10.1201/EBK1439808184. [W]
**3.3 Walker E., Nowacki A. S.** *Understanding Equivalence and Noninferiority Testing.* J. Gen. Intern. Med.
26(2):192–196, 2011, doi:10.1007/s11606-010-1513-8. [W]
**3.4 Lakens D.** *Equivalence Tests: A Practical Primer for t Tests, Correlations, and Meta-Analyses.* Soc. Psychol.
Personal. Sci. 8(4):355–362, 2017, doi:10.1177/1948550617697177. [W]
**3.5 FDA.** *Non-Inferiority Clinical Trials to Establish Effectiveness. Guidance for Industry.* CDER/CBER, listopad
2016. **EMEA.** *Guideline on the Choice of the Non-Inferiority Margin*, EMEA/CPMP/EWP/2158/99, 2005 (zastępowany
przez EMA/301654/2025, status: projekt). [W]
→ **Dla nas:** test non-inferiority to jedna strona TOST, czyli dolna granica jednostronnego przedziału
(1−α) dla nachylenia > −δ. Margines musi być **uzasadniony merytorycznie i statystycznie przed zebraniem danych**
(EMA, FDA). U Lakensa nazywa się to „smallest effect size of interest”. Testu dla nachylenia nie ma w tych źródłach
wprost, ale konstrukcja „przedział vs margines” przenosi się na dowolny parametr.

### 3b. Testy permutacyjne warstwowe, mało jednostek
**3.6 Ernst M. D.** *Permutation Methods: A Basis for Exact Inference.* Stat. Sci. 19(4):676–685, 2004,
doi:10.1214/088342304000000396. [W]
**3.7 Edgington E. S., Onghena P.** *Randomization Tests*, wyd. 4, Chapman & Hall/CRC, 2007,
doi:10.1201/9781420011814. [W]
**3.8 Phipson B., Smyth G. K.** *Permutation P-values Should Never Be Zero.* Stat. Appl. Genet. Mol. Biol. 9(1):39,
2010, doi:10.2202/1544-6115.1585. [W]
**3.9 Holm S.** *A Simple Sequentially Rejective Multiple Test Procedure.* Scand. J. Stat. 6(2):65–70, 1979 (bez
DOI, JSTOR 4615733). [W co do danych; JSTOR id z pamięci, Ś]
→ **Dla nas:** test permutacyjny jest dokładny tylko wtedy, gdy permutowane jednostki są wymienialne przy H0
(Ernst). Permutować trzeba całe **przebiegi**, nie rundy, bo rundy w przebiegu są zależne. Najmniejsze osiągalne p
wynosi 1/|zbiór permutacji w warstwach| i trzeba je podać obok progu Holma. Przy próbkowaniu Monte Carlo liczyć
p = (b+1)/(m+1) (Phipson i Smyth). Przy 6 warstwach wniosek dotyczy tych 6 zbiorów (wnioskowanie
randomizacyjne), a nie populacji zbiorów (Edgington i Onghena). Należy to napisać wprost.

### 3c. Statystyka rekordów
**3.10 Foster F. G., Stuart A.** *Distribution-Free Tests in Time-Series Based on the Breaking of Records.* J. R.
Stat. Soc. B 16(1):1–13, 1954, doi:10.1111/j.2517-6161.1954.tb00143.x. [W]
**3.11 Glick N.** *Breaking Records and Breaking Boards.* Amer. Math. Monthly 85(1):2–26, 1978,
doi:10.1080/00029890.1978.11994501. [W]
**3.12 Arnold B. C., Balakrishnan N., Nagaraja H. N.** *Records.* Wiley, 1998, doi:10.1002/9781118150412. [W]
→ **Dla nas:** przy ciągu wymienialnym o ciągłym rozkładzie wskaźniki „rekord w i” są niezależne, P = 1/i, a
E[liczba rekordów] = H_n (Glick, Arnold i in.). Foster i Stuart to gotowy test trendu oparty na rekordach, więc P3
nie jest pomysłem ad hoc. **Zastrzeżenia:** (a) accuracy ma **remisy** (skończony zbiór walidacyjny), a H_n
zakłada ciągłość. Trzeba zdefiniować rekord ścisły i łamać remisy losowo albo permutować empirycznie zamiast
używać H_n. (b) Rundy nieudane (bez accuracy) też trzeba obsłużyć: pominąć je, ale zachować ich pozycję. (c) Rundy
pod sterownikiem adaptacyjnym nie są wymienialne nawet bez uczenia się, bo działania zależą od historii. H0 jest
więc konstrukcją porównawczą, nie modelem procesu.

### 3d. Dekompozycja różnicy odsetków
**3.13 Kitagawa E. M.** *Components of a Difference Between Two Rates.* J. Amer. Stat. Assoc. 50(272):1168–1194,
1955, doi:10.1080/01621459.1955.10501299. [W]
**3.14 Das Gupta P.** *Standardization and Decomposition of Rates: A User's Manual.* U.S. Bureau of the Census,
Current Population Reports P23-186, 1993. [W]
→ **Dla nas:** standaryzacja bezpośrednia daje wynik zależny od wyboru standardu (składu klas wykonawcy A, B albo
puli). Kitagawa proponuje wersję symetryczną: średnią z obu standardów, przy której suma „skład + naprawa w klasie”
równa się całej luce bez reszty. To powinna być wersja główna P1. Das Gupta to uogólnienie na więcej czynników i
porównań. Warstwy z zerem porażek danej klasy psują symetrię i trzeba to opisać.

### 3e. κ Cohena i LLM jako oceniający
**3.15 Cohen J.** *A Coefficient of Agreement for Nominal Scales.* Educ. Psychol. Meas. 20(1):37–46, 1960,
doi:10.1177/001316446002000104. [W]
**3.16 Feinstein A. R., Cicchetti D. V.** *High agreement but low kappa: I. The problems of two paradoxes.* J. Clin.
Epidemiol. 43(6):543–549, 1990, doi:10.1016/0895-4356(90)90158-L. [W]
**3.17 Gwet K. L.** *Computing inter-rater reliability and its variance in the presence of high agreement.* Br. J.
Math. Stat. Psychol. 61(1):29–48, 2008, doi:10.1348/000711006X126600. [W]
**3.18 Landis J. R., Koch G. G.** *The Measurement of Observer Agreement for Categorical Data.* Biometrics
33(1):159–174, 1977, doi:10.2307/2529310. [W]
**3.19 Zheng L. i in.** *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena.* NeurIPS 2023 (Datasets &
Benchmarks); arXiv:2306.05685. [W]
**3.20 Panickssery A., Bowman S. R., Feng S.** *LLM Evaluators Recognize and Favor Their Own Generations.* NeurIPS
2024; arXiv:2404.13076. [W]
**3.21 Kim E., Garg A., Peng K., Garg N.** *Correlated Errors in Large Language Models.* ICML 2025, PMLR
267:30038–30066; arXiv:2506.07962. [W]
**3.22 Kohli G.** *Nine Judges, Two Effective Votes: Correlated Errors Undermine LLM Evaluation Panels.*
arXiv:2605.29800, 2026 (preprint). [W co do istnienia, wynik nierecenzowany]
→ **Dla nas:** (a) przy częstości „wykonana” ok. 80% κ jest zaniżone mimo wysokiej zgodności (paradoks
Feinsteina i Cicchettiego). Trzeba raportować zgodność surową, zgodność dodatnią i ujemną oraz κ i AC1 Gwet z
przedziałami. Progów Landisa i Kocha nie używać jako kryterium. (b) Dwaj oceniający z tym samym modelem bazowym
mają **skorelowane błędy** (Kim i in.: przy wspólnym błędzie modele zgadzają się w 60% przypadków, a panel 9
modeli daje ok. 2 efektywne głosy). Wysokie κ między nimi świadczy o **powtarzalności procedury oceny**, nie o
trafności. (c) Jeśli oceniający pochodzi z tej samej rodziny co wykonawca (np. Qwen), możliwa jest preferencja
własnych wytworów (Panickssery i in.). Rodzinę modelu oceniającego trzeba ujawnić.

---

## 4. Pojęcia niezawodności

**4.1 Avižienis A., Laprie J.-C., Randell B., Landwehr C.** *Basic Concepts and Taxonomy of Dependable and Secure
Computing.* IEEE Trans. Dependable Secure Comput. 1(1):11–33, 2004, doi:10.1109/TDSC.2004.2. [W, potwierdzone
w Crossref]
Łańcuch defekt → błąd → awaria (*fault → error → failure*), atrybuty (dostępność, niezawodność...) i środki
(tolerowanie defektów, usuwanie...).
→ **Dla nas:** nazewnictwo klas porażek. Kod, który nie wykonał akcji, to **awaria usługi wobec specyfikacji**
(akcja), nawet gdy kod działa. Naprawa w rundzie to tolerowanie defektów przez odtworzenie (*recovery*). Wymuszanie
kontraktu to detekcja błędu z ponowieniem (*retry*).

**4.2 Trivedi K. S.** *Probability and Statistics with Reliability, Queuing, and Computer Science Applications*, wyd.
2, Wiley, 2016, doi:10.1002/9781119285441. [W]
**4.3 Rausand M., Barros A., Høyland A.** *System Reliability Theory: Models, Statistical Methods, and
Applications*, wyd. 3, Wiley, 2020, doi:10.1002/9781119373940. [W]
→ **Dla nas:** podręcznikowe źródło dwustanowego łańcucha Markowa (działa / nie działa), dostępności stacjonarnej
A = MTTF/(MTTF+MTTR), a w czasie dyskretnym A = a/(a+b) przy P(1→0)=b i P(0→1)=a, oraz MTTF = 1/b i MTTR = 1/a
w rundach. Model zakłada jednorodność w czasie i własność Markowa rzędu 1. Należy to sprawdzić (P2 dotyczy
jednorodności, a rząd 1 można sprawdzić porównaniem z rzędem 2).

**4.4 Wilson E. B.** *Probable Inference, the Law of Succession, and Statistical Inference.* J. Amer. Stat. Assoc.
22(158):209–212, 1927, doi:10.1080/01621459.1927.10502953. [W]
→ Przedziały dla trafności detektora (97% na 98 rundach).

---

## 5. LLM w pętli sterowania i w automatyce (osadzenie w profilu PAR)

**5.1 Liang J. i in.** *Code as Policies: Language Model Programs for Embodied Control.* ICRA 2023, s. 9493–9500,
doi:10.1109/ICRA48891.2023.10160591; arXiv:2209.07753. [W]
LLM pisze kod polityki sterowania robotem. Kod jest elementem wykonawczym.
→ Najbliższa analogia „LLM jako aktuator przez kod”. Nie mierzą wierności wykonania polecenia w pętli zamkniętej.

**5.2 Koziolek H., Gruener S., Ashiwal V.** *ChatGPT for PLC/DCS Control Logic Generation.* IEEE ETFA 2023,
doi:10.1109/ETFA54631.2023.10275411. [W]
**5.3 Fakih M. i in.** *LLM4PLC: Harnessing Large Language Models for Verifiable Programming of PLCs in Industrial
Control Systems.* ICSE-SEIP 2024, s. 192–203, doi:10.1145/3639477.3639743. [W]
LLM generuje kod PLC, a pętla weryfikacji (składnia, model checking) z informacją zwrotną go poprawia.
→ To bezpośredni odpowiednik ramienia z wymuszaniem kontraktu (weryfikacja, potem ponowna generacja) w automatyce
przemysłowej. Warto go zacytować przy uzasadnieniu tego ramienia.

**5.4 Xia Y., Shenoy M., Jazdi N., Weyrich M.** *Towards Autonomous System: Flexible Modular Production System
Enhanced with Large Language Model Agents.* IEEE ETFA 2023, doi:10.1109/ETFA54631.2023.10275362. [W]
Kontynuacja: **Xia Y., Jazdi N. i in.** *Control Industrial Automation System with Large Language Model Agents.*
IEEE ETFA 2025, doi:10.1109/ETFA65518.2025.11205539. [W]
→ Agenci LLM sterują systemem produkcyjnym. To argument, że „LLM w pętli sterowania” jest tematem automatyki
(ETFA to konferencja IEEE IES).

**5.5 Guo X. i in. (Dullerud G., Seiler P., Hu B.)** *ControlAgent: Automating Control System Design via Novel
Integration of LLM Agents and Domain Expertise.* arXiv:2410.19811, 2024. [W]
**5.6 Kevian D. i in.** *Capabilities of Large Language Models in Control Engineering: A Benchmark Study on GPT-4,
Claude 3 Opus, and Gemini 1.0 Ultra (ControlBench).* arXiv:2404.03647, 2024. [W; pisownia nazwiska pierwszego autora
do sprawdzenia w PDF]
→ LLM jako projektant lub stroiciel regulatora w środowisku teorii sterowania. Nie badają niezawodności wykonania
w rundach.

**Wniosek do pkt 5:** prace o LLM w automatyce dotyczą generacji kodu sterującego i projektowania regulatorów.
Nie znalazłem pracy, która traktuje LLM jako **element wykonawczy o mierzonej wierności** wewnątrz pętli ze
sterownikiem bandyckim. To jest pozycja artykułu i można ją bezpiecznie sformułować jako „nie znaleźliśmy” (nie
„nie istnieje”).

---

## Rekomendacje dla protokołu (plan v2)

1. **Nazwać tryb przypisania nagrody według Della Penny i in. (2016).** Obecna pętla to *Chosen* (ITT), symulacja
   „tylko rundy czyste” to *Comply*, a „rozdzielenie na wykonane akcje” to *Actual*. W protokole zapisać z góry, że
   Comply i Actual mogą mieć żal liniowy, gdy wierność zależy od kontekstu. Wynik P4 (wierność zależy od akcji) jest
   więc warunkiem, przy którym ramię z wymuszaniem kontraktu *może* zaszkodzić. To jest hipoteza dwustronna, a nie
   „czystsza nagroda = lepiej”.
2. **W ramieniu z wymuszaniem kontraktu zapisać, co trafia do sterownika, gdy po 2 ponowieniach kontrakt dalej nie
   jest spełniony** (nagroda 0, brak aktualizacji, nagroda z ostatniej wersji). Każdy wariant to inny protokół
   z 1.1. Koszt liczyć w tokenach i wywołaniach przy równym budżecie (Olausson i in.), a wynik raportować także
   na jednostkę kosztu.
3. **Założenie A0 („ramię = wykonana akcja”, Agrawal i Goyal, Russo i in.) zapisać jawnie** i nie twierdzić, że
   gwarancje Thompsona obowiązują. Przy skażeniu w ok. 40% rund budżet C rośnie liniowo w T (Lykouris i in.;
   Gupta i in.).
4. **Margines δ w P2 uzasadnić przed liczeniem, merytorycznie i statystycznie** (EMA 2005, FDA 2016, Lakens 2017).
   Na przykład: δ = 1 pp na rundę oznacza 7 pp skumulowanego spadku w rundach 1–7, a to wielkość porównywalna
   z [różnicą między wykonawcami lub zmiennością między ziarnami]. Test jako jednostronny przedział (1−α) dla
   nachylenia z dolną granicą > −δ. Podać też, przy jakim δ wynik by się odwrócił (analiza wrażliwości).
5. **Testy permutacyjne:** permutować całe przebiegi w obrębie warstwy (zbiór), nigdy rundy. Podać liczbę
   różnych permutacji i najmniejsze osiągalne p dla każdej hipotezy, p = (b+1)/(m+1) przy Monte Carlo. Napisać
   wprost, że wniosek jest randomizacyjny i dotyczy tych 6 zbiorów (Ernst; Edgington i Onghena).
6. **P3 (rekordy): zdefiniować rekord ścisły, regułę remisów i obsługę rund bez wyniku.** Wartości referencyjnej
   E = H_n używać tylko opisowo. Rozkład zerowy budować permutacją rzeczywistych wartości w przebiegu, co
   automatycznie uwzględnia remisy. Cytować Fostera i Stuarta (1954) jako klasyczny test oparty na rekordach.
7. **P1: wersja główna to symetryczna dekompozycja Kitagawy** (średnia z dwóch standardów, bez reszty). Standaryzacja
   względem jednego standardu tylko jako wrażliwość. Ujawnić, że taksonomia klas powstała po obejrzeniu danych.
8. **Zgodność ocen:** nie nazywać κ między agentami opartymi na tym samym (albo pokrewnym) modelu „zgodnością
   niezależnych oceniających”. Nazwać ją „powtarzalnością oceny automatycznej”. Raportować zgodność surową, dodatnią
   i ujemną, κ i AC1 Gwet z przedziałami (paradoks przy częstości 80%). Ujawnić rodzinę modelu oceniającego wobec
   wykonawców (preferencja własnych wytworów). Trafność detektora oprzeć na ocenie odniesienia, najlepiej z
   choćby małą próbką oceny ludzkiej.
9. **Model Markowa:** zapisać założenia (jednorodność, rząd 1). Rząd sprawdzić porównaniem z łańcuchem rzędu 2.
   Oznaczenia według Avižienisa i in. (awaria wobec specyfikacji obejmuje „kod działa, ale nie wykonał akcji”)
   oraz Trivediego (A = a/(a+b), MTTF = 1/b, MTTR = 1/a w rundach).
10. **Osadzenie w PAR:** we wstępie zestawić Code as Policies, LLM4PLC, Koziolka i Xia (LLM w automatyce)
    z MLE-bench, AIDE i Du i in. 2026 (agentowe AutoML bez miar na poziomie decyzji). Lukę sformułować jako „nie
    znaleźliśmy pomiaru wierności elementu wykonawczego LLM w pętli z bandytą”. Przy powtórzeniach raportować
    pass^k (τ-bench) obok pass@k.
