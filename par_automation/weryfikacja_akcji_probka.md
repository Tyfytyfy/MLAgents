# Weryfikacja wykonania akcji Thompsona: próbka z prawdziwymi diffami

30 rund wylosowanych z każdej kategorii regexowego sprawdzania (ziarno 0): 8 „tylko zamówiona”, 8 „zamówiona + inne”,
8 „coś innego”, 6 „nic”. Diff to kod lidera → nowy kod, po usunięciu komentarzy i pustych linii, skrócony do 60 linii.
Ocena „na oko”: Claude, 1.12.2026. Do sprawdzenia przez autora. Wnioski: `architektura_ifac_vs_teraz.md`, część 4.

## 0. tylko zamówiona: zamówiono `HYPERPARAMETERS`, regex wykrył `HYPERPARAMETERS`

- Przebieg: `main/loops/north_mini_code_1.0/qwen3.8_27b/r0_d0/qsar-biodeg__s0`, iteracja 6, rewizja 0, lider `code_0_0.py`
- Zmienione sekcje (diff tekstowy): HYPERPARAMETERS, IMPORTS
- **Ocena:** poprawnie: strojenie (RandomizedSearchCV na tym samym modelu)

```diff
+from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
+from scipy.stats import loguniform, randint
-model = Pipeline([
+base = Pipeline([
+param_distributions = {
+    'classifier__C': loguniform(1e-3, 1e3),
+    'classifier__penalty': ['l1', 'l2'],
+    'classifier__solver': ['liblinear', 'saga']
+}
+model = RandomizedSearchCV(
+    base,
+    param_distributions=param_distributions,
+    n_iter=20,
+    cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
+    scoring='accuracy',
+    random_state=42,
+    n_jobs=1,
+    refit=True
+)
```

## 1. tylko zamówiona: zamówiono `decision_rule`, regex wykrył `decision_rule`

- Przebieg: `main/loops/qwen3.8_27b/qwen3.8_27b_think/r0_d0/credit-approval__s1`, iteracja 5, rewizja 0, lider `code_0_0.py`
- Zmienione sekcje (diff tekstowy): ALGORITHM_SELECTION, HYPERPARAMETERS
- **Ocena:** poprawnie: reguła decyzyjna (opakowanie z progami z cross_val_predict)

```diff
+from sklearn.linear_model import LogisticRegression
+from sklearn.base import ClassifierMixin, BaseEstimator
+from sklearn.model_selection import cross_val_predict
+from sklearn.base import clone
+from sklearn.metrics import balanced_accuracy_score
+import numpy as np
+class Wrapper(ClassifierMixin, BaseEstimator):
+    def __init__(self, estimator=None, n_folds=3, n_grid=100):
+        self.estimator = estimator
+        self.n_folds = n_folds
+        self.n_grid = n_grid
+    def fit(self, X, y):
+        y_arr = np.asarray(y)
+        classes = np.unique(y_arr)
+        n_classes = len(classes)
+        oof_proba = cross_val_predict(
+            self.estimator, X, y_arr, cv=self.n_folds, method="predict_proba"
+        )
+        best_score = -1.0
+        best_weights = np.ones(n_classes)
+        if n_classes == 2:
+            for w0 in np.linspace(0.3, 2.5, self.n_grid):
+                weights = np.array([w0, 1.0])
+                weighted = oof_proba * weights
+                preds = classes[weighted.argmax(axis=1)]
+                score = balanced_accuracy_score(y_arr, preds)
+                if score > best_score:
+                    best_score = score
+                    best_weights = weights
+        else:
+            weights = np.ones(n_classes)
+            for _ in range(3):
+                for i in range(n_classes):
+                    best_i = -1.0
+                    best_i_w = weights[i]
+                    for w in np.linspace(0.3, 2.5, self.n_grid):
+                        tw = weights.copy()
+                        tw[i] = w
+                        weighted = oof_proba * tw
+                        preds = classes[weighted.argmax(axis=1)]
+                        score = balanced_accuracy_score(y_arr, preds)
+                        if score > best_i:
+                            best_i = score
+                            best_i_w = w
+                    weights[i] = best_i_w
+                weighted = oof_proba * weights
+                preds = classes[weighted.argmax(axis=1)]
+                score = balanced_accuracy_score(y_arr, preds)
+                if score > best_score:
+                    best_score = score
+                    best_weights = weights.copy()
+        self._weights = best_weights
+        self._classes = classes
+        self._fitted_estimator = clone(self.estimator).fit(X, y)
+        return self
+    def predict_proba(self, X):
+        proba = self._fitted_estimator.predict_proba(X)
+        weighted = proba * self._weights
+        weighted = weighted / weighted.sum(axis=1, keepdims=True)
+        return weighted
… (skrócone)
```

## 2. tylko zamówiona: zamówiono `HYPERPARAMETERS`, regex wykrył `HYPERPARAMETERS`

- Przebieg: `main/loops/north_mini_code_1.0/qwen3.8_27b_think/r0_d0/qsar-biodeg__s1`, iteracja 1, rewizja 0, lider `code_0_0.py`
- Zmienione sekcje (diff tekstowy): HYPERPARAMETERS, IMPORTS
- **Ocena:** poprawnie: strojenie

```diff
+from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
+from scipy.stats import loguniform, randint
-model = Pipeline(steps=[
+base = Pipeline(steps=[
-    ('classifier', LogisticRegression(solver='lbfgs', max_iter=1000, class_weight='balanced', random_state=42))
+    ('classifier', LogisticRegression(random_state=42, max_iter=1000, class_weight='balanced'))
+param_distributions = {
+    'classifier__C': loguniform(1e-3, 1e3),
+    'classifier__penalty': ['l1', 'l2'],
+    'classifier__solver': ['liblinear', 'saga']
+}
+model = RandomizedSearchCV(
+    base,
+    param_distributions=param_distributions,
+    n_iter=20,
+    cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
+    scoring='accuracy',
+    random_state=42,
+    n_jobs=1,
+    refit=True
+)
```

## 3. tylko zamówiona: zamówiono `ALGORITHM_SELECTION`, regex wykrył `ALGORITHM_SELECTION`

- Przebieg: `main_north2/loops/devstral_small_2/north_mini_code_1.0/r0_d0/eucalyptus__s0`, iteracja 7, rewizja 1, lider `code_3_0.py`
- Zmienione sekcje (diff tekstowy): ALGORITHM_SELECTION, HYPERPARAMETERS
- **Ocena:** poprawnie: zmiana algorytmu (LogReg → CatBoost); regex nie zauważył, że przy okazji zniknął StandardScaler z potoku

```diff
-from sklearn.linear_model import LogisticRegression
-from sklearn.linear_model import LogisticRegression
+from catboost import CatBoostClassifier
-model = Pipeline([
-    ('preprocessor', preprocessor),
-    ('scaler', StandardScaler()),
-    ('classifier', LogisticRegression(multi_class='multinomial', solver='lbfgs', max_iter=1000, random_state=42)),
-])
+model = CatBoostClassifier(iterations=1000, depth=6, learning_rate=0.05, loss_function='CrossEntropy', random_state=42)
```

## 4. tylko zamówiona: zamówiono `derived_features`, regex wykrył `derived_features`

- Przebieg: `main/loops/qwen3.8_27b/qwen3.8_27b_think/r0_d0/cylinder-bands__s0`, iteracja 7, rewizja 0, lider `code_6_0.py`
- Zmienione sekcje (diff tekstowy): FEATURE_ENGINEERING
- **Ocena:** poprawnie: nowe cechy

```diff
+X['ink_visc_temp'] = X['viscosity'] / (X['ink_temperature'] + 1)
+X['solvent_ink_ratio'] = X['solvent_pct'] / (X['ink_pct'] + 1)
+X['varnish_ink_ratio'] = X['varnish_pct'] / (X['ink_pct'] + 1)
+X['blade_pressure_roller'] = X['blade_pressure'] / (X['roller_durometer'] + 1)
+X['esa_power'] = X['ESA_Voltage'] * X['ESA_Amperage']
+X['speed_per_caliper'] = X['press_speed'] / (X['caliper'] + 0.001)
+X['roughness_caliper'] = X['roughness'] / (X['caliper'] + 0.001)
+X['high_viscosity'] = (X['viscosity'] > 60).astype(int)
+X['high_blade_pressure'] = (X['blade_pressure'] > 50).astype(int)
+X['ink_mix_total'] = X['ink_pct'] + X['solvent_pct'] + X['varnish_pct']
+X['current_anode_ratio'] = X['current_density'] / (X['anode_space_ratio'] + 1)
+X['hardener_wax'] = X['hardener'] / (X['wax'] + 0.1)
+numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
+categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
```

## 5. tylko zamówiona: zamówiono `decision_rule`, regex wykrył `decision_rule`

- Przebieg: `main/loops/devstral_small_2/devstral_small_2/r0_d0/mfeat-zernike__s0`, iteracja 5, rewizja 0, lider `code_2_0.py`
- Zmienione sekcje (diff tekstowy): ALGORITHM_SELECTION, HYPERPARAMETERS
- **Ocena:** poprawnie: reguła decyzyjna

```diff
+from sklearn.base import BaseEstimator, ClassifierMixin
+from sklearn.model_selection import cross_val_predict
+import numpy as np
+class Wrapper(BaseEstimator, ClassifierMixin):
+    def __init__(self, estimator=None, threshold_strategy='adaptive'):
+        self.estimator = estimator
+        self.threshold_strategy = threshold_strategy
+        self.classes_ = None
+        self.thresholds_ = None
+        self.estimator_fitted_ = None
+    def fit(self, X, y):
+        self.classes_ = np.unique(y)
+        n_classes = len(self.classes_)
+        proba = cross_val_predict(
+            self.estimator, X, y, 
+            cv=3, method='predict_proba',
+            n_jobs=-1
+        )
+        if self.threshold_strategy == 'adaptive':
+            self.thresholds_ = self._calculate_adaptive_thresholds(proba, y)
+        else:
+            self.thresholds_ = self._calculate_uniform_thresholds(proba, y)
+        self.estimator_fitted_ = self.estimator.fit(X, y)
+        return self
+    def _calculate_adaptive_thresholds(self, proba, y):
+        thresholds = []
+        for i in range(proba.shape[1]):
+            class_proba = proba[:, i]
+            class_labels = (y == self.classes_[i])
+            n_samples = min(50, len(class_proba))
+            threshold_candidates = np.linspace(0, 1, n_samples)
+            best_f1 = 0
+            best_threshold = 0.5
+            for threshold in threshold_candidates:
+                pred = (class_proba >= threshold).astype(int)
+                pred_labels = np.zeros(len(y), dtype=int)
+                pred_labels[class_proba >= threshold] = self.classes_[i]
+                tp = np.sum((pred_labels == self.classes_[i]) & (y == self.classes_[i]))
+                fp = np.sum((pred_labels == self.classes_[i]) & (y != self.classes_[i]))
+                fn = np.sum((pred_labels != self.classes_[i]) & (y == self.classes_[i]))
+                precision = tp / (tp + fp + 1e-10)
+                recall = tp / (tp + fn + 1e-10)
+                f1 = 2 * (precision * recall) / (precision + recall + 1e-10)
+                if f1 > best_f1:
+                    best_f1 = f1
+                    best_threshold = threshold
+            thresholds.append(best_threshold)
+        return np.array(thresholds)
+    def _calculate_uniform_thresholds(self, proba, y):
+        from sklearn.metrics import f1_score
+        best_threshold = 0.5
+        best_f1 = 0
+        for threshold in np.linspace(0.1, 0.9, 9):
+            pred = np.argmax(proba >= threshold, axis=1)
+            f1 = f1_score(y, pred, average='weighted')
+            if f1 > best_f1:
+                best_f1 = f1
+                best_threshold = threshold
+        return np.full(proba.shape[1], best_threshold)
+    def predict_proba(self, X):
… (skrócone)
```

## 6. tylko zamówiona: zamówiono `decision_rule`, regex wykrył `decision_rule`

- Przebieg: `main/loops/qwen3.8_27b_think/qwen3.8_27b/r0_d0/credit-approval__s1`, iteracja 4, rewizja 0, lider `code_3_0.py`
- Zmienione sekcje (diff tekstowy): ALGORITHM_SELECTION, HYPERPARAMETERS
- **Ocena:** poprawnie: reguła decyzyjna

```diff
+from sklearn.base import BaseEstimator, ClassifierMixin
+from sklearn.model_selection import cross_val_predict
+from sklearn.metrics import precision_score, recall_score
+import numpy as np
+import copy
+class Wrapper(ClassifierMixin, BaseEstimator):
+    def __init__(self, estimator=None, n_inner_folds=3, random_state=42):
+        self.estimator = estimator
+        self.n_inner_folds = n_inner_folds
+        self.random_state = random_state
+    def fit(self, X, y):
+        if self.estimator is None:
+            raise ValueError("estimator must not be None")
+        self.classes_ = np.unique(y)
+        n_classes = len(self.classes_)
+        if n_classes == 2:
+            idx_c0 = list(self.classes_).index(self.classes_[0])
+            idx_c1 = list(self.classes_).index(self.classes_[1])
+            try:
+                oof_proba = cross_val_predict(
+                    self.estimator, 
+                    X, 
+                    y, 
+                    cv=self.n_inner_folds, 
+                    method='predict_proba'
+                )
+            except Exception:
+                temp_est = copy.deepcopy(self.estimator)
+                temp_est.fit(X, y)
+                oof_proba = temp_est.predict_proba(X)
+            p_c1 = oof_proba[:, idx_c1] if idx_c1 < oof_proba.shape[1] else oof_proba[:, 1]
+            y_map = {c: i for i, c in enumerate(self.classes_)}
+            y_binary = np.array([y_map[v] for v in y])
+            try:
+                idx_target = list(self.classes_).index('c1')
+            except ValueError:
+                idx_target = 1 if n_classes == 2 else -1
+            if idx_target < 0 or idx_target >= oof_proba.shape[1]:
+                self.threshold_ = 0.5
+            else:
+                p_target = oof_proba[:, idx_target]
+                best_f1 = -1
+                best_thresh = 0.5
+                thresholds = np.linspace(0.05, 0.95, 19)
+                for t in thresholds:
+                    preds = (p_target > t).astype(int)
+                    pred_labels = np.array([self.classes_[1] if p == 1 else self.classes_[0] for p in preds])
+                    f1_val = f1_score(y, pred_labels, average='weighted', zero_division=0)
+                    if f1_val > best_f1:
+                        best_f1 = f1_val
+                        best_thresh = t
+                self.threshold_ = best_thresh
+        else:
+            self.threshold_ = None
+        self.estimator_ = copy.deepcopy(self.estimator)
+        self.estimator_.fit(X, y)
+        return self
+    def predict_proba(self, X):
+        if self.estimator_ is None:
+            raise RuntimeError("Wrapper must be fitted before calling predict_proba")
… (skrócone)
```

## 7. tylko zamówiona: zamówiono `HYPERPARAMETERS`, regex wykrył `HYPERPARAMETERS`

- Przebieg: `main/loops/qwen3.8_27b/north_mini_code_1.0/r0_d0/mfeat-zernike__s1`, iteracja 4, rewizja 0, lider `code_1_0.py`
- Zmienione sekcje (diff tekstowy): HYPERPARAMETERS, IMPORTS
- **Ocena:** poprawnie: strojenie

```diff
+from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
+from scipy.stats import loguniform, randint
-model = Pipeline(steps=[
+from sklearn.linear_model import LogisticRegression
+base = Pipeline(steps=[
-    ('classifier', LogisticRegression(max_iter=10000, C=1.0, multi_class='multinomial', random_state=42))
+    ('classifier', LogisticRegression(max_iter=10000, multi_class='multinomial', random_state=42))
+param_dist = {
+    'classifier__C': loguniform(1e-3, 1e3)
+}
+model = RandomizedSearchCV(
+    base,
+    param_distributions=param_dist,
+    n_iter=20,
+    cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
+    scoring='accuracy',
+    random_state=42,
+    n_jobs=1,
+    refit=True
+)
```

## 8. zamówiona + inne: zamówiono `feature_selection`, regex wykrył `ALGORITHM_SELECTION, feature_selection`

- Przebieg: `main/loops/qwen3.5_9b_think/devstral_small_2/r0_d0/qsar-biodeg__s0`, iteracja 3, rewizja 0, lider `code_1_0.py`
- Zmienione sekcje (diff tekstowy): HYPERPARAMETERS, IMPORTS
- **Ocena:** zamówiona OK (selekcja cech); „zmiana algorytmu” to FAŁSZYWY ALARM: ExtraTrees wewnątrz SelectFromModel policzony jako nowy model; przeoczony RobustScaler

```diff
+from sklearn.ensemble import ExtraTreesClassifier
+from sklearn.feature_selection import SelectKBest, mutual_info_classif, SelectFromModel, VarianceThreshold
+from sklearn.pipeline import Pipeline
+from xgboost import XGBClassifier
-model = XGBClassifier(scale_pos_weight=2, max_depth=5, learning_rate=0.1, n_estimators=200, subsample=0.8, colsample_bytree=0.8, random_state=42)
+model = Pipeline([
+    ('scaler', RobustScaler()),
+    ('variance_threshold', VarianceThreshold(threshold=0.1)),
+    ('select_kbest', SelectKBest(mutual_info_classif, k=20)),
+    ('select_from_model', SelectFromModel(ExtraTreesClassifier(random_state=42), threshold='median')),
+    ('classifier', XGBClassifier(scale_pos_weight=2, max_depth=5, learning_rate=0.1, n_estimators=200, subsample=0.8, colsample_bytree=0.8, random_state=42))
+])
```

## 9. zamówiona + inne: zamówiono `encoding_method`, regex wykrył `HYPERPARAMETERS, encoding_method`

- Przebieg: `main/loops/qwen3.8_27b/qwen3.8_27b/r0_d0/eucalyptus__s0`, iteracja 6, rewizja 1, lider `code_1_1.py`
- Zmienione sekcje (diff tekstowy): ALGORITHM_SELECTION, IMPORTS
- **Ocena:** zamówiona OK (kodowanie); dodatkowo prawdziwa zmiana w sekcji algorytmu (Voting/SVC)

```diff
-from sklearn.preprocessing import StandardScaler, OrdinalEncoder, LabelEncoder
+from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder, OrdinalEncoder
+from sklearn.compose import ColumnTransformer
+from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, VotingClassifier
+from sklearn.svm import SVC
-RANDOM_SEED = 42
-random.seed(RANDOM_SEED)
-np.random.seed(RANDOM_SEED)
-from sklearn.linear_model import LogisticRegression
```

## 10. zamówiona + inne: zamówiono `feature_selection`, regex wykrył `ALGORITHM_SELECTION, class_balancing, feature_selection`

- Przebieg: `main_north2/loops/qwen3.5_9b_think/north_mini_code_1.0/r0_d0/qsar-biodeg__s0`, iteracja 4, rewizja 0, lider `code_1_0.py`
- Zmienione sekcje (diff tekstowy): HYPERPARAMETERS, IMPORTS
- **Ocena:** zamówiona OK (selekcja); „zmiana algorytmu” FAŁSZYWA (ExtraTrees w selektorze); SMOTE to prawdziwa dodatkowa zmiana

```diff
+from sklearn.feature_selection import SelectKBest, mutual_info_classif, VarianceThreshold
+from sklearn.ensemble import ExtraTreesClassifier
+from sklearn.feature_selection import SelectFromModel
+from xgboost import XGBClassifier
+from imblearn.pipeline import Pipeline as ImblearnPipeline
+from imblearn.over_sampling import SMOTE
-model = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
+model = ImblearnPipeline([
+    ('scaler', RobustScaler()),
+    ('selector', SelectKBest(score_func=mutual_info_classif, k='all')),
+    ('var_thresh', VarianceThreshold()),
+    ('selfrommodel', SelectFromModel(ExtraTreesClassifier(random_state=42))),
+    ('classifier', XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42))
+])
```

## 11. zamówiona + inne: zamówiono `feature_selection`, regex wykrył `ALGORITHM_SELECTION, encoding_method, feature_selection`

- Przebieg: `main/loops/qwen3.8_27b_think/north_mini_code_1.0/r0_d0/mfeat-zernike__s1`, iteracja 4, rewizja 1, lider `code_0_0.py`
- Zmienione sekcje (diff tekstowy): FEATURE_ENGINEERING, HYPERPARAMETERS
- **Ocena:** zamówiona OK (selekcja); „zmiana algorytmu” FAŁSZYWA (ExtraTrees w selektorze); kodowanie to prawdziwa dodatkowa zmiana

```diff
-from sklearn.preprocessing import StandardScaler, LabelEncoder
+from sklearn.preprocessing import StandardScaler
+from sklearn.preprocessing import LabelEncoder
+from sklearn.compose import ColumnTransformer
+from sklearn.pipeline import Pipeline
+from sklearn.feature_selection import SelectKBest, SelectFromModel, VarianceThreshold
+from sklearn.feature_selection import mutual_info_classif
+from sklearn.ensemble import ExtraTreesClassifier
+from sklearn.model_selection import StratifiedKFold
+from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report)
-from sklearn.pipeline import Pipeline
-from sklearn.compose import ColumnTransformer
-preprocessor = ColumnTransformer(
-    transformers=[
-        ('num', StandardScaler(), numerical_cols)
-    ],
-    remainder='passthrough'
-)
+from sklearn.impute import SimpleImputer
+numeric_imputer = SimpleImputer(strategy='mean')
+from sklearn.preprocessing import OneHotEncoder
+if categorical_cols:
+    categorical_encoder = OneHotEncoder(handle_unknown='ignore', drop='first')
+    preprocessor = ColumnTransformer(
+        transformers=[
+            ('num', Pipeline(steps=[('imputer', numeric_imputer), ('scaler', StandardScaler())]), numerical_cols),
+            ('cat', categorical_encoder, categorical_cols)
+        ],
+        remainder='passthrough'
+    )
+else:
+    preprocessor = ColumnTransformer(
+        transformers=[
+            ('num', Pipeline(steps=[('imputer', numeric_imputer), ('scaler', StandardScaler())]), numerical_cols)
+        ],
+        remainder='passthrough'
+    )
+selector_mutual = SelectKBest(score_func=mutual_info_classif, k='all')
+selector_tree = SelectFromModel(ExtraTreesClassifier(random_state=RANDOM_SEED, n_estimators=100))
+selector_var = VarianceThreshold()
-    ('classifier', LogisticRegression(C=1.0, max_iter=2000, solver='lbfgs', multi_class='multinomial', penalty='l2', random_state=42))
+    ('select_mutual', selector_mutual),
+    ('select_tree', selector_tree),
+    ('select_var', selector_var),
+    ('classifier', LogisticRegression(C=1.0, max_iter=2000, solver='lbfgs',
+                                       multi_class='multinomial', penalty='l2',
+                                       random_state=RANDOM_SEED))
+model = pipe
-model = pipe
+print('Pipeline execution completed successfully.')
```

## 12. zamówiona + inne: zamówiono `scaling_method`, regex wykrył `HYPERPARAMETERS, scaling_method`

- Przebieg: `main/loops/qwen3.5_9b_think/devstral_small_2/r0_d0/mfeat-zernike__s1`, iteracja 1, rewizja 1, lider `code_0_0.py`
- Zmienione sekcje (diff tekstowy): FEATURE_ENGINEERING, HYPERPARAMETERS, IMPORTS
- **Ocena:** zamówiona OK (skalowanie); „strojenie” wątpliwe: przebudowa potoku (dodany imputer), nie zmiana parametrów

```diff
-from sklearn.preprocessing import StandardScaler, LabelEncoder
+from sklearn.preprocessing import RobustScaler, LabelEncoder
-preprocessor = Pipeline(steps=[
-    ('scaler', StandardScaler())
-])
-    ('preprocessor', preprocessor),
+    ('imputer', SimpleImputer()),
+    ('scaler', RobustScaler()),
```

## 13. zamówiona + inne: zamówiono `derived_features`, regex wykrył `derived_features, encoding_method`

- Przebieg: `main/loops/qwen3.8_27b/qwen3.8_27b_think/r0_d0/eucalyptus__s0`, iteracja 3, rewizja 0, lider `code_0_0.py`
- Zmienione sekcje (diff tekstowy): FEATURE_ENGINEERING, IMPORTS
- **Ocena:** zamówiona OK (nowe cechy); dodatkowo prawdziwa zmiana kodowania (Ordinal → OneHot)

```diff
-from sklearn.preprocessing import StandardScaler, OrdinalEncoder
+from sklearn.preprocessing import StandardScaler, OneHotEncoder
+X['Slenderness'] = X['Ht'] / X['DBH']
+X['Biomass_Proxy'] = X['DBH'] * X['Ht']
+X['Total_Form'] = X['Stem_Fm'] + X['Crown_Fm'] + X['Brnch_Fm']
+X['Surv_Vig'] = X['Surv'] * X['Vig']
+X['Aridity_Index'] = X['Altitude'] / X['Rainfall']
+X['Severe_Frost'] = (X['Frosts'] <= -3).astype(int)
+X['Trial_Age'] = X['Year'] - 1980
+X['Good_InsRes'] = (X['Ins_res'] >= 3).astype(int)
+X['Canopy_Quality'] = X['Crown_Fm'] + X['Brnch_Fm']
+X['Surv_Above_50'] = (X['Surv'] >= 50).astype(int)
-        ('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
+        ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
```

## 14. zamówiona + inne: zamówiono `decision_rule`, regex wykrył `class_balancing, decision_rule`

- Przebieg: `main/loops/qwen3.5_9b_think/qwen3.5_9b_think/r0_d0/cylinder-bands__s1`, iteracja 4, rewizja 1, lider `code_3_1.py`
- Zmienione sekcje (diff tekstowy): ALGORITHM_SELECTION, HYPERPARAMETERS, IMPORTS
- **Ocena:** zamówiona OK (reguła decyzyjna); balansowanie prawdopodobnie prawdziwe

```diff
-from sklearn.pipeline import Pipeline
+from sklearn.pipeline import Pipeline, make_pipeline
+from sklearn.base import BaseEstimator, ClassifierMixin
+from sklearn.model_selection import cross_val_predict
+import numpy as np
+class BalancedThresholdWrapper(BaseEstimator, ClassifierMixin):
+    def __init__(self, estimator=None, threshold_method='weighted'):
+        self.estimator = estimator
+        self.threshold_method = threshold_method
+        self.thresholds_ = None
+    def fit(self, X, y):
+        from sklearn.base import clone
+        cloned_estimator = clone(self.estimator)
+        oof_proba = cross_val_predict(cloned_estimator, X, y, cv=3, method='predict_proba')
+        if len(np.unique(y)) == 2:
+            best_f1 = 0
+            best_thresholds = None
+            for t in np.arange(0.35, 0.65, 0.05):
+                pred = (oof_proba[:, 1] >= t).astype(int)
+                f1 = f1_score(y, pred, average='binary', zero_division=0)
+                if f1 > best_f1:
+                    best_f1 = f1
+                    best_thresholds = t
+            self.thresholds_ = np.array([0.5, best_thresholds or 0.4])
+        else:
+            self.thresholds_ = np.array([0.5] * len(np.unique(y)))
+        self.estimator.fit(X, y)
+        return self
+    def predict_proba(self, X):
+        proba = self.estimator.predict_proba(X)
+        if proba.shape[1] == 2:
+            return proba
+        else:
+            return np.zeros((X.shape[0], 1))
+    def predict(self, X):
+        proba = self.predict_proba(X)
+        thresholds = getattr(self, 'thresholds_', None)
+        if thresholds is not None and len(np.unique(y)) == 2:
+            return (proba[:, 1] >= thresholds[1]).astype(int)
+        else:
+            return proba.argmax(axis=1)
-model = Pipeline(steps=[
-    ('preprocessor', preprocessor),
-    ('classifier', RandomForestClassifier(n_estimators=100, max_depth=None, random_state=42, class_weight='balanced'))
-])
+base_estimator = RandomForestClassifier(n_estimators=100, random_state=RANDOM_SEED, n_jobs=-1)
+model = BalancedThresholdWrapper(estimator=base_estimator)
```

## 15. zamówiona + inne: zamówiono `ALGORITHM_SELECTION`, regex wykrył `ALGORITHM_SELECTION, class_balancing, encoding_method`

- Przebieg: `main/loops/qwen3.8_27b_think/qwen3.8_27b_think/r0_d0/splice__s0`, iteracja 6, rewizja 1, lider `code_0_0.py`
- Zmienione sekcje (diff tekstowy): ALGORITHM_SELECTION, FEATURE_ENGINEERING, HYPERPARAMETERS, IMPORTS
- **Ocena:** zamówiona OK (LGBM zamiast XGB); dodatkowo prawdziwa zmiana kodowania

```diff
-from sklearn.preprocessing import OneHotEncoder
+from sklearn.preprocessing import OrdinalEncoder
+from sklearn.compose import ColumnTransformer
-from xgboost import XGBClassifier
+from lightgbm import LGBMClassifier
+cols_to_map = [c for c in affected_cols if c in X.columns]
+if cols_to_map:
+    mapper = RareCodeMapper(columns=cols_to_map, rare_codes=rare_codes)
+    X = mapper.transform(X)
-from xgboost import XGBClassifier
+from lightgbm import LGBMClassifier
-model = Pipeline(steps=[
-    ('rare_code_mapper', RareCodeMapper(columns=affected_cols, rare_codes=rare_codes)),
-    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
-    ('classifier', XGBClassifier(
-        n_estimators=400,
-        max_depth=6,
-        learning_rate=0.08,
-        subsample=0.8,
-        colsample_bytree=0.7,
-        min_child_weight=4,
-        gamma=0.1,
-        reg_alpha=0.1,
-        reg_lambda=1.0,
-        objective='multi:softprob',
-        num_class=3,
-        eval_metric='mlogloss',
-        random_state=42,
-        n_jobs=-1
+if numerical_cols:
+    preprocessor = ColumnTransformer([
+        ('cat', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1), categorical_cols),
+        ('num', 'passthrough', numerical_cols)
+    ], remainder='drop')
+else:
+    preprocessor = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
+model = Pipeline([
+    ('preprocessor', preprocessor),
+    ('clf', LGBMClassifier(
+        num_leaves=31, max_depth=6, learning_rate=0.04, n_estimators=800,
+        min_child_samples=25, subsample=0.8, subsample_freq=1,
+        colsample_bytree=0.75, reg_alpha=0.1, reg_lambda=1.5,
+        class_weight='balanced', verbose=-1, random_state=42
```

## 16. coś innego: zamówiono `HYPERPARAMETERS`, regex wykrył `ALGORITHM_SELECTION, ensemble`

- Przebieg: `main_north2/loops/qwen3.8_27b/north_mini_code_1.0/r0_d0/mfeat-zernike__s0`, iteracja 4, rewizja 0, lider `code_3_1.py`
- Zmienione sekcje (diff tekstowy): HYPERPARAMETERS
- **Ocena:** BŁĄD REGEXU: to jest strojenie (RandomizedSearchCV); import wielu klas policzony jako zmiana algorytmu i ensemble

```diff
+from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
+from sklearn.pipeline import Pipeline
+from scipy.stats import loguniform, randint
-model = LogisticRegression(max_iter=1000, C=1.0, solver='lbfgs', multi_class='auto', n_jobs=-1, random_state=42)
+from sklearn.preprocessing import StandardScaler
+from sklearn.impute import SimpleImputer
+from sklearn.linear_model import LogisticRegression
+from sklearn.svm import SVC
+from sklearn.neighbors import KNeighborsClassifier
+from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier, VotingClassifier, StackingClassifier
+from sklearn.ensemble import HistGradientBoostingClassifier
+from sklearn.tree import DecisionTreeClassifier
+from sklearn.neural_network import MLPClassifier
+base = Pipeline([
+    ('imputer', SimpleImputer(strategy='median')),
+    ('scaler', StandardScaler()),
+    ('classifier', LogisticRegression(max_iter=1000, solver='lbfgs', multi_class='auto', n_jobs=1, random_state=42))
+])
+param_distributions = {
+    'classifier__C': loguniform(1e-3, 1e3)
+}
+model = RandomizedSearchCV(
+    base,
+    param_distributions=param_distributions,
+    n_iter=20,
+    cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
+    scoring='accuracy',
+    random_state=42,
+    n_jobs=1,
+    refit=True
+)
```

## 17. coś innego: zamówiono `ensemble`, regex wykrył `ALGORITHM_SELECTION`

- Przebieg: `main/loops/qwen3.8_27b_think/qwen3.8_27b_think/r0_d0/mfeat-zernike__s1`, iteracja 7, rewizja 0, lider `code_5_0.py`
- Zmienione sekcje (diff tekstowy): ALGORITHM_SELECTION, HYPERPARAMETERS
- **Ocena:** BŁĄD REGEXU: to jest ensemble (nowy członek w StackingClassifier); executed_actions nie porównuje składu zespołu

```diff
+from sklearn.linear_model import LogisticRegression
+from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, StackingClassifier
+from sklearn.pipeline import Pipeline
+from sklearn.preprocessing import StandardScaler
-            ('lr', LogisticRegression(C=1.0, max_iter=2000, solver='lbfgs', multi_class='multinomial', penalty='l2', random_state=42)),
-            ('rf', RandomForestClassifier(n_estimators=300, max_depth=12, min_samples_leaf=4, max_features='sqrt', random_state=42, n_jobs=-1))
+            ('rf', RandomForestClassifier(n_estimators=300, max_depth=12, min_samples_leaf=4, max_features='sqrt', random_state=42, n_jobs=-1)),
+            ('hgb', HistGradientBoostingClassifier(max_iter=300, max_depth=8, learning_rate=0.1, min_samples_leaf=20, random_state=42)),
+            ('lr', LogisticRegression(C=1.0, max_iter=2000, solver='lbfgs', multi_class='multinomial', penalty='l2', random_state=42))
```

## 18. coś innego: zamówiono `HYPERPARAMETERS`, regex wykrył `ALGORITHM_SELECTION`

- Przebieg: `main/loops/qwen3.8_27b/north_mini_code_1.0/r0_d0/cylinder-bands__s1`, iteracja 3, rewizja 1, lider `code_0_0.py`
- Zmienione sekcje (diff tekstowy): ALGORITHM_SELECTION, DATA_LOADING, FEATURE_ENGINEERING, FEATURE_IMPORTANCE, HYPERPARAMETERS, IMPORTS
- **Ocena:** niejasne: duża przebudowa całego skryptu

```diff
-from sklearn.compose import ColumnTransformer
-from sklearn.pipeline import Pipeline
-from sklearn.impute import KNNImputer, SimpleImputer
-from sklearn.preprocessing import OneHotEncoder, RobustScaler
-from sklearn.ensemble import RandomForestClassifier
-from sklearn.model_selection import StratifiedKFold
-from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
+import sys
+from sklearn.preprocessing import LabelEncoder
-import random
-import pandas as pd
-import numpy as np
-import json
-from sklearn.compose import ColumnTransformer
-from sklearn.pipeline import Pipeline
-from sklearn.impute import KNNImputer, SimpleImputer
-from sklearn.preprocessing import OneHotEncoder, RobustScaler
-from sklearn.ensemble import RandomForestClassifier
-from sklearn.model_selection import StratifiedKFold
-from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
-RANDOM_SEED = 42
-random.seed(RANDOM_SEED)
-np.random.seed(RANDOM_SEED)
-data = pd.read_csv('data.csv')
+try:
+    data = pd.read_csv('data.csv')
+except FileNotFoundError as e:
+    sys.stderr.write(f'File not found: {e}\n')
+    sys.exit(1)
+label_encoder = LabelEncoder()
+y = label_encoder.fit_transform(y)
+X = X.fillna(0)
+assert X.isnull().sum().sum() == 0, 'NaN values still present after imputation'
+from sklearn.compose import ColumnTransformer
+from sklearn.pipeline import Pipeline
+from sklearn.impute import SimpleImputer
+from sklearn.preprocessing import RobustScaler, OneHotEncoder
-    ('imputer', KNNImputer(n_neighbors=5)),
+    ('imputer', SimpleImputer(strategy='median')),
-from sklearn.ensemble import RandomForestClassifier
-model = Pipeline([
-    ('preprocessor', preprocessor),
-    ('classifier', RandomForestClassifier(n_estimators=200, max_depth=5, min_samples_leaf=5, random_state=42))
-])
-try:
-    _fi_est = _est
-    _fi_est = getattr(_fi_est, "best_estimator_", _fi_est)
-    if hasattr(_fi_est, "steps"):
-        _fi_est = _fi_est.steps[-1][1]
-    _fi_est = getattr(_fi_est, "best_estimator_", _fi_est)
-    if hasattr(_fi_est, "feature_importances_"):
-        _fi_vals = _np.asarray(_fi_est.feature_importances_, dtype=float)
-    elif hasattr(_fi_est, "coef_"):
-        _fi_vals = _np.abs(_np.atleast_2d(_np.asarray(_fi_est.coef_, dtype=float))).mean(axis=0)
-    else:
-        _fi_vals = None
-    _fi_names = list(X.columns) if hasattr(X, "columns") else []
-    if _fi_vals is not None and len(_fi_names) != len(_fi_vals):
-        _fi_names = [f"f{_i}" for _i in range(len(_fi_vals))]
-    _fi = ({} if _fi_vals is None else
… (skrócone)
```

## 19. coś innego: zamówiono `ALGORITHM_SELECTION`, regex wykrył `HYPERPARAMETERS`

- Przebieg: `main/loops/devstral_small_2/north_mini_code_1.0/r0_d0/eucalyptus__s1`, iteracja 6, rewizja 0, lider `code_5_0.py`
- Zmienione sekcje (diff tekstowy): ALGORITHM_SELECTION, HYPERPARAMETERS
- **Ocena:** BŁĄD REGEXU: to jest zmiana algorytmu (CatBoost); CatBoostClassifier nie ma na liście modeli

```diff
+from catboost import CatBoostClassifier
+model = CatBoostClassifier(iterations=500, learning_rate=0.05, depth=6, l2_leaf_reg=3, random_state=42)
```

## 20. coś innego: zamówiono `class_balancing`, regex wykrył `ALGORITHM_SELECTION, decision_rule, encoding_method`

- Przebieg: `main/loops/qwen3.8_27b/qwen3.8_27b/r0_d0/splice__s1`, iteracja 6, rewizja 1, lider `code_2_0.py`
- Zmienione sekcje (diff tekstowy): ALGORITHM_SELECTION, DATA_LOADING, HYPERPARAMETERS, IMPORTS
- **Ocena:** niejasne: widać zmianę kodowania, balansowania nie widać w skrócie

```diff
-from sklearn.preprocessing import OneHotEncoder
+from sklearn.impute import SimpleImputer
+from sklearn.compose import ColumnTransformer
+from sklearn.pipeline import Pipeline
+from sklearn.preprocessing import OrdinalEncoder
-for col in X.columns:
-    if X[col].dtype != 'category':
-        X[col] = X[col].astype('category')
-if numerical_cols:
-    for col in numerical_cols:
-        X[col] = X[col].astype('category')
-        if col not in categorical_cols:
-            categorical_cols.append(col)
-from sklearn.ensemble import HistGradientBoostingClassifier
-from sklearn.impute import SimpleImputer
-from sklearn.preprocessing import OneHotEncoder
-import random
-import pandas as pd
-import numpy as np
-import json
-from sklearn.ensemble import HistGradientBoostingClassifier
-from sklearn.preprocessing import OneHotEncoder
-from imblearn.pipeline import Pipeline as ImbPipeline
-from imblearn.over_sampling import SMOTE
-from sklearn.base import BaseEstimator, ClassifierMixin
-from sklearn.model_selection import cross_val_predict
-from sklearn.metrics import f1_score
-from sklearn.utils.validation import check_is_fitted
-from sklearn.utils.multiclass import unique_labels
-import copy
-RANDOM_SEED = 42
-random.seed(RANDOM_SEED)
-np.random.seed(RANDOM_SEED)
-class DecisionRuleWrapper(ClassifierMixin, BaseEstimator):
-    def __init__(self, estimator=None, n_folds=3):
-        self.estimator = estimator
-        self.n_folds = n_folds
-    def get_params(self, deep=True):
-        return {"estimator": self.estimator, "n_folds": self.n_folds}
-    def set_params(self, **params):
-        if "estimator" in params:
-            self.estimator = params["estimator"]
-        if "n_folds" in params:
-            self.n_folds = params["n_folds"]
-        return self
-    def fit(self, X, y):
-        self.classes_ = unique_labels(y)
-        try:
-            oof_proba = cross_val_predict(
-                self.estimator,
-                X,
-                y,
-                cv=self.n_folds,
-                method="predict_proba",
-                n_jobs=-1
-            )
-        except Exception:
-            oof_proba = None
-        self.weights_ = np.ones(len(self.classes_))
-        if oof_proba is not None:
… (skrócone)
```

## 21. coś innego: zamówiono `decision_rule`, regex wykrył `HYPERPARAMETERS`

- Przebieg: `main/loops/qwen3.8_27b_think/qwen3.8_27b/r0_d0/qsar-biodeg__s1`, iteracja 3, rewizja 0, lider `code_2_1.py`
- Zmienione sekcje (diff tekstowy): ALGORITHM_SELECTION, HYPERPARAMETERS
- **Ocena:** BŁĄD REGEXU: to jest reguła decyzyjna (opakowanie z progami), wzorzec jej nie rozpoznał

```diff
+from sklearn.base import BaseEstimator, ClassifierMixin
+from sklearn.model_selection import cross_val_predict, StratifiedKFold
+from sklearn.metrics import f1_score
+import numpy as np
+class Wrapper(BaseEstimator, ClassifierMixin):
+    def __init__(self, estimator=None, n_folds_threshold=3):
+        self.estimator = estimator
+        self.n_folds_threshold = n_folds_threshold
+    def fit(self, X, y):
+        try:
+            cv = StratifiedKFold(n_splits=self.n_folds_threshold, shuffle=True, random_state=42)
+            oof_proba = cross_val_predict(
+                self.estimator, 
+                X, 
+                y, 
+                cv=cv, 
+                method="predict_proba"
+            )
+        except Exception:
+            self.estimator.fit(X, y)
+            oof_proba = self.estimator.predict_proba(X)
+        self.classes_ = np.sort(np.unique(y))
+        n_classes = len(self.classes_)
+        best_f1 = -1
+        best_w0 = 1.0
+        best_w1 = 1.0
+        weights_range = np.linspace(0.1, 10.0, 100)
+        if n_classes == 2:
+            for w1 in weights_range:
+                p0 = oof_proba[:, 0] * 1.0 
+                p1 = oof_proba[:, 1] * w1
+                pred_labels_idx = np.argmax(np.column_stack([p0, p1]), axis=1)
+                pred_y = self.classes_[pred_labels_idx]
+                try:
+                    current_f1 = f1_score(y, pred_y, average='weighted', zero_division=0)
+                except Exception:
+                    current_f1 = 0
+                if current_f1 > best_f1:
+                    best_f1 = current_f1
+                    best_w0 = 1.0
+                    best_w1 = w1
+        else:
+            best_w0 = 1.0
+            best_w1 = 1.0
+        self.weights_ = np.array([best_w0, best_w1])
+        from sklearn.base import clone
+        self.estimator_ = clone(self.estimator)
+        self.estimator_.fit(X, y)
+        return self
+    def predict_proba(self, X):
+        proba = self.estimator_.predict_proba(X)
+        est_classes = self.estimator_.classes_
+        weight_map = dict(zip(self.classes_, self.weights_))
+        ordered_weights = np.array([weight_map[cls] for cls in est_classes])
+        weighted_proba = proba * ordered_weights
+        row_sums = weighted_proba.sum(axis=1, keepdims=True)
+        row_sums[row_sums == 0] = 1
+        weighted_proba = weighted_proba / row_sums
+        return weighted_proba
+    def predict(self, X):
… (skrócone)
```

## 22. coś innego: zamówiono `encoding_method`, regex wykrył `HYPERPARAMETERS`

- Przebieg: `main/loops/qwen3.5_9b_think/qwen3.8_27b_think/r0_d0/eucalyptus__s1`, iteracja 6, rewizja 1, lider `code_5_0.py`
- Zmienione sekcje (diff tekstowy): ALGORITHM_SELECTION, DATA_LOADING, FEATURE_ENGINEERING, HYPERPARAMETERS, IMPORTS
- **Ocena:** poprawnie: kodowania cech nie zrobiono (zakodowano tylko etykietę y)

```diff
-from sklearn.preprocessing import StandardScaler, OneHotEncoder, RobustScaler, PowerTransformer
+from sklearn.preprocessing import StandardScaler, OneHotEncoder, RobustScaler, PowerTransformer, LabelEncoder
+from sklearn.base import ClassifierMixin, BaseEstimator, clone
+from sklearn.model_selection import cross_val_predict
-y = data['Utility']
+y_raw = data['Utility']
+if y_raw.dtype == 'object' or y_raw.dtype.name == 'category':
+    le = LabelEncoder()
+    y = le.fit_transform(y_raw)
+else:
+    y = y_raw.astype(int)
-X['Ht_over_DBH'] = X['Ht'] / (X['DBH'] + 1e-6)
-X['DBH_times_Ht'] = X['DBH'] * X['Ht']
-X['Surv_times_Vig'] = X['Surv'] * X['Vig']
-X['Form_Sum'] = X['Stem_Fm'] + X['Crown_Fm'] + X['Brnch_Fm']
-X['Rain_per_Alt'] = X['Rainfall'] / (X['Altitude'] + 1e-6)
-X['High_Alt'] = (X['Altitude'] > 200).astype(int)
-X['Low_Surv'] = (X['Surv'] < 50).astype(int)
-X['Crown_over_Stem'] = X['Crown_Fm'] / (X['Stem_Fm'] + 1)
-X['Vig_plus_Ins'] = X['Vig'] + X['Ins_res']
-numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
-categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
-numerical_transformer = Pipeline(steps=[
-    ('imputer', KNNImputer(n_neighbors=5)),
-    ('scaler', StandardScaler())
-])
-if categorical_cols:
-    categorical_transformer = Pipeline(steps=[
-        ('imputer', SimpleImputer(strategy='most_frequent')),
-        ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
-    ])
-else:
-    categorical_transformer = 'drop'
-transformers = [('num', numerical_transformer, numerical_cols)]
-if categorical_cols:
-    transformers.append(('cat', categorical_transformer, categorical_cols))
-preprocessor = ColumnTransformer(transformers=transformers, remainder='drop')
+if 'Ht' in X.columns and 'DBH' in X.columns:
+    X['Ht_over_DBH'] = X['Ht'] / (X['DBH'] + 1e-6)
+if 'DBH' in X.columns and 'Ht' in X.columns:
+    X['DBH_times_Ht'] = X['DBH'] * X['Ht']
+if 'Surv' in X.columns and 'Vig' in X.columns:
+    X['Surv_times_Vig'] = X['Surv'] * X['Vig']
+if all(c in X.columns for c in ['Stem_Fm', 'Crown_Fm', 'Brnch_Fm']):
+    X['Form_Sum'] = X['Stem_Fm'] + X['Crown_Fm'] + X['Brnch_Fm']
+if 'Rainfall' in X.columns and 'Altitude' in X.columns:
+    X['Rain_per_Alt'] = X['Rainfall'] / (X['Altitude'] + 1e-6)
+if 'Altitude' in X.columns:
+    X['High_Alt'] = (X['Altitude'] > 200).astype(int)
+if 'Surv' in X.columns:
+    X['Low_Surv'] = (X['Surv'] < 50).astype(int)
+if 'Crown_Fm' in X.columns and 'Stem_Fm' in X.columns:
+    X['Crown_over_Stem'] = X['Crown_Fm'] / (X['Stem_Fm'] + 1)
+if 'Vig' in X.columns and 'Ins_res' in X.columns:
+    X['Vig_plus_Ins'] = X['Vig'] + X['Ins_res']
-from sklearn.linear_model import LogisticRegression
-from sklearn.base import ClassifierMixin, BaseEstimator, clone
-from sklearn.model_selection import cross_val_predict, StratifiedKFold
-import numpy as np
-        est_classes = np.unique(y)  # same as self.classes_ for a well-formed fit
… (skrócone)
```

## 23. coś innego: zamówiono `ALGORITHM_SELECTION`, regex wykrył `HYPERPARAMETERS, scaling_method`

- Przebieg: `main/loops/devstral_small_2/north_mini_code_1.0/r0_d0/splice__s1`, iteracja 5, rewizja 0, lider `code_3_0.py`
- Zmienione sekcje (diff tekstowy): ALGORITHM_SELECTION, HYPERPARAMETERS
- **Ocena:** BŁĄD REGEXU: to jest zmiana algorytmu (XGB → CatBoost); przy okazji usunięte skalowanie i SMOTE

```diff
-from sklearn.preprocessing import StandardScaler
+from catboost import CatBoostClassifier
-scaler = StandardScaler()
-sampler = SMOTE(random_state=RANDOM_SEED)
-model = XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=1.5, random_state=RANDOM_SEED)
-final_pipeline = ImbPipeline(steps=[
-    ('scaler', scaler),
-    ('sampler', sampler),
-    ('classifier', model)
-])
+model = CatBoostClassifier(iterations=1000, learning_rate=0.05, depth=6, l2_leaf_reg=3, class_weights=None, random_state=42)
```

## 24. nic: zamówiono `encoding_method`, regex wykrył `nic`

- Przebieg: `main/loops/qwen3.5_9b_think/qwen3.5_9b_think/r0_d0/cylinder-bands__s1`, iteracja 3, rewizja 1, lider `code_2_0.py`
- Zmienione sekcje (diff tekstowy): DATA_LOADING, FEATURE_ENGINEERING, IMPORTS
- **Ocena:** prawdopodobnie BŁĄD: dodany OneHotEncoder w przebudowanym preprocessingu (koder był już w pliku, więc zbiór nazw się nie zmienił)

```diff
-from sklearn.impute import KNNImputer, SimpleImputer
-from sklearn.preprocessing import RobustScaler
+from sklearn.impute import SimpleImputer
+from sklearn.preprocessing import RobustScaler, OneHotEncoder
+if y.dtype == object:
+    y = y.map({v: i for i, v in enumerate(y.unique())}).astype(int)
+elif len(np.unique(y)) > 2:
+    y = y.map({v: i for i, v in enumerate(sorted(y.unique()))}).astype(int)
-        ('num_impute_scale', KNNImputer(n_neighbors=5), numerical_cols),
-        ('cat_impute', SimpleImputer(strategy='most_frequent'), categorical_cols),
-        ('cat_encode', None, categorical_cols) # Will be handled in next step inside RF logic? No, need OHE here.
-    ])
-preprocessor = ColumnTransformer(
-    transformers=[
-        ('num_pipeline', Pipeline(steps=[('imputer', KNNImputer(n_neighbors=5)), ('scaler', RobustScaler())]), numerical_cols),
-        ('cat_pipeline', Pipeline(steps=[('imputer', SimpleImputer(strategy='most_frequent')), ('encoder', None)]), categorical_cols)
-    ])
-preprocessor = ColumnTransformer(
-    transformers=[
-        ('num', Pipeline(steps=[('imputer', KNNImputer(n_neighbors=5)), ('scaler', RobustScaler())]), numerical_cols),
-        ('cat', Pipeline(steps=[('imputer', SimpleImputer(strategy='most_frequent')), ('encoder', None)]), categorical_cols)
-    ])
-preprocessor = ColumnTransformer(
-    transformers=[
-        ('num', Pipeline(steps=[('imputer', KNNImputer(n_neighbors=5)), ('scaler', RobustScaler())]), numerical_cols),
-        ('cat', Pipeline(steps=[('imputer', SimpleImputer(strategy='most_frequent'))]), categorical_cols)
-    ])
-from sklearn.preprocessing import OneHotEncoder
-preprocessor = ColumnTransformer(
-    transformers=[
-        ('num', Pipeline(steps=[('imputer', KNNImputer(n_neighbors=5)), ('scaler', RobustScaler())]), numerical_cols),
-        ('cat', Pipeline(steps=[('imputer', SimpleImputer(strategy='most_frequent')), ('encoder', OneHotEncoder(handle_unknown='ignore'))]), categorical_cols)
-    ])
+        ('num_pipeline', Pipeline(steps=[
+            ('imputer', SimpleImputer(strategy='median')),
+            ('scaler', RobustScaler())
+        ]), numerical_cols),
+        ('cat_encode', Pipeline(steps=[
+            ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
+        ]), categorical_cols)
+    ], remainder='drop')
```

## 25. nic: zamówiono `ensemble`, regex wykrył `nic`

- Przebieg: `main/loops/devstral_small_2/qwen3.8_27b_think/r0_d0/cylinder-bands__s1`, iteracja 1, rewizja 1, lider `code_0_0.py`
- Zmienione sekcje (diff tekstowy): żadna
- **Ocena:** poprawnie: kod bez zmian

```diff
```

## 26. nic: zamówiono `encoding_method`, regex wykrył `nic`

- Przebieg: `main/loops/qwen3.5_9b_think/qwen3.8_27b_think/r0_d0/cylinder-bands__s1`, iteracja 2, rewizja 0, lider `code_1_0.py`
- Zmienione sekcje (diff tekstowy): FEATURE_ENGINEERING, IMPORTS
- **Ocena:** prawdopodobnie BŁĄD: zmiana parametru kodera (max_categories=10); regex widzi tylko nazwy klas

```diff
-from sklearn.impute import KNNImputer, SimpleImputer
+from sklearn.impute import SimpleImputer
-    ('imputer', KNNImputer(n_neighbors=5)),
+    ('imputer', SimpleImputer(strategy='median')),
-        ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
+        ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False, max_categories=10))
```

## 27. nic: zamówiono `derived_features`, regex wykrył `nic`

- Przebieg: `main/loops/qwen3.8_27b/devstral_small_2/r0_d0/qsar-biodeg__s1`, iteracja 7, rewizja 1, lider `code_5_0.py`
- Zmienione sekcje (diff tekstowy): FEATURE_ENGINEERING
- **Ocena:** niejasne: widać tylko usunięcia w sekcji cech

```diff
-preprocessor = ColumnTransformer(
-    transformers=[
-        ('num', Pipeline(steps=[
-            ('imputer', SimpleImputer(strategy='median')),
-            ('scaler', RobustScaler())
-        ]), numerical_cols),
-    ],
-    remainder='passthrough'
-)
-model = Pipeline(steps=[
-    ('preprocessor', preprocessor),
-    ('classifier', RandomForestClassifier(
-        n_estimators=200, 
-        max_depth=None, 
-        min_samples_split=2, 
-        class_weight='balanced', 
-        random_state=42, 
-        n_jobs=-1
-    ))
-])
```

## 28. nic: zamówiono `HYPERPARAMETERS`, regex wykrył `nic`

- Przebieg: `main/loops/qwen3.8_27b/qwen3.8_27b_think/r0_d0/mfeat-zernike__s0`, iteracja 1, rewizja 0, lider `code_0_0.py`
- Zmienione sekcje (diff tekstowy): żadna
- **Ocena:** poprawnie: dodane same importy

```diff
+from sklearn.pipeline import Pipeline
+from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
+from scipy.stats import loguniform, randint
```

## 29. nic: zamówiono `decision_rule`, regex wykrył `nic`

- Przebieg: `main/loops/qwen3.8_27b/north_mini_code_1.0/r0_d0/credit-approval__s1`, iteracja 2, rewizja 1, lider `code_1_1.py`
- Zmienione sekcje (diff tekstowy): żadna
- **Ocena:** poprawnie: kod bez zmian

```diff
```
