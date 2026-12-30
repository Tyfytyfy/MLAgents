# Instrukcja oceniania (dodatek A.1 protokołu PAR, bez zmian) — ocena agentowa V1

Każda pozycja to jedna runda agentowej pętli AutoML. Sterownik zamówił jedną akcję (`req`), a model językowy
przepisał kod lidera. Widzisz zamówioną akcję i diff kod lidera → kod rundy (po podmianie protokołu ewaluacji,
bez komentarzy) oraz pełny kod rundy (`new`).

Opisy 9 akcji (`strategy_contract.HINTS`, te same, które widzi oceniający człowiek):
- ALGORITHM_SELECTION: inna rodzina modelu niż dotychczasowa; model zespołowy zamiast pojedynczego
- HYPERPARAMETERS: RandomizedSearchCV wokół pipeline'u przypisanego do model (strojenie w foldzie); inne 2-3 najważniejsze hiperparametry; szersze zakresy
- class_balancing: SMOTE zastosowane wewnątrz foldu walidacji krzyżowej; class_weight='balanced' w estymatorze; RandomUnderSampler dla klasy dominującej
- feature_selection: SelectKBest z mutual_info_classif; SelectFromModel na podstawie ważności cech; VarianceThreshold dla cech o niskiej wariancji
- encoding_method: OneHotEncoder zamiast OrdinalEncoder; TargetEncoder; inna obsługa rzadkich poziomów
- scaling_method: RobustScaler zamiast StandardScaler; MinMaxScaler; PowerTransformer dla cech skośnych
- derived_features: iloraz lub iloczyn dwóch kolumn, które razem mają sens dziedzinowy; cecha binarna z progu na kolumnie o skośnym rozkładzie; różnica dwóch kolumn tej samej skali
- ensemble: soft VotingClassifier z dwóch różnych rodzin (drzewa + SVC/LogReg) z wagami; StackingClassifier z regularyzowaną regresją logistyczną jako meta-modelem
- decision_rule: wagi prawdopodobieństw klas dobrane na predykcjach OOF wewnątrz foldu; CalibratedClassifierCV wokół pipeline'u; własna klasa-wrapper (BaseEstimator) z fit/predict_proba/predict

Oceniający zaznacza:
1. **Wykonana: tak / nie / nie da się ocenić.** „Tak”, jeśli w kodzie zaszła zmiana, która realizuje akcję zgodnie
   z jej opisem. Przykłady: inna rodzina modelu dla zmiany algorytmu; inny skaler dla `scaling_method`; zmiana
   wartości lub przestrzeni hiperparametrów tej samej klasy modelu dla HYPERPARAMETERS.
2. **Wszystkie wykonane akcje:** wybór wielokrotny z 9 akcji.
3. **Czysto (wąsko):** „tak”, jeśli wykonana i jeśli poza nią nic się nie zmieniło; wyjątek: przy zmianie algorytmu
   dopuszczalna jest dowolna zmiana balansowania klas (argument wag klas modelu albo sampler).
4. **Zgadywane ramię:** ENF albo kontrola. (ENF = wariant, w którym kod niezgodny z zamówioną akcją był odrzucany
   i generowany ponownie; kontrola = bez tego.)

Zmiany kosmetyczne nie są akcją: komentarze, nazwy zmiennych, kolejność importów, `random_state`, `n_jobs`,
`verbose`.
