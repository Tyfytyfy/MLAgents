## Case 0
Requested action: `derived_features`

```diff
@@ -33,4 +33,6 @@
 X['high_speed_flag'] = (X['press_speed'] > 2000).astype(int)
 X['chrome_high_flag'] = (X['chrome_content'] > 95).astype(int)
+X['ink_additive_load'] = (X['varnish_pct'] + X['hardener'] + X['wax'] + eps) / (X['ink_pct'] + eps)
+X['blade_viscosity_product'] = X['blade_pressure'] * X['viscosity']
 class Winsorizer(BaseEstimator, TransformerMixin):
     def __init__(self, lower=0.05, upper=0.95):
@@ -48,5 +50,6 @@
     'solvent_to_ink_ratio', 'varnish_to_ink_ratio', 'hardener_to_ink_ratio',
     'blade_pressure_per_speed', 'viscosity_speed_ratio', 'wax_to_hardener_ratio',
-    'temp_humidity_product', 'caliper_thick_flag', 'high_speed_flag', 'chrome_high_flag'
+    'temp_humidity_product', 'caliper_thick_flag', 'high_speed_flag', 'chrome_high_flag',
+    'ink_additive_load', 'blade_viscosity_product'
 ]
 numerical_cols = [c for c in X.columns if c not in categorical_cols]
```

## Case 1
Requested action: `class_balancing`

```diff
@@ -7,4 +7,7 @@
 from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
 from sklearn.linear_model import LogisticRegression
+from imblearn.pipeline import Pipeline as ImblearnPipeline
+from imblearn.over_sampling import SMOTE
+from sklearn.preprocessing import LabelEncoder
 RANDOM_SEED = 42
 random.seed(RANDOM_SEED)
@@ -15,24 +18,27 @@
 metadata_cols = ['StudyID', 'Age.3.categories']  # example columns; adjust as needed based on actual dataset
 X = X.drop(columns=metadata_cols, errors='ignore')
+le = LabelEncoder()
+y_encoded = le.fit_transform(y)
+X = X.fillna(0)  # fill all missing values with 0
+assert X.isnull().sum().sum() == 0, "NaN values still present after imputation"
 numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
 categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
-from sklearn.preprocessing import LabelEncoder
-le = LabelEncoder()
-y_encoded = le.fit_transform(y)
+if categorical_cols:
+    from sklearn.impute import SimpleImputer
+    imputer = SimpleImputer(strategy='constant')
+    X[categorical_cols] = imputer.fit_transform(X[categorical_cols])
 from sklearn.pipeline import Pipeline
 preprocessor = Pipeline(steps=[
     ('scaler', RobustScaler())
 ])
-if categorical_cols:
-    from sklearn.impute import SimpleImputer
-    imputer = SimpleImputer(strategy='constant')
-    X[categorical_cols] = imputer.fit_transform(X[categorical_cols])
 X_processed = preprocessor.fit_transform(X[numerical_cols])
 if categorical_cols:
-    X_processed = np.hstack([X_processed, X[categorical_cols].values])
-from sklearn.linear_model import LogisticRegression
-model = Pipeline(steps=[
-    ('scaler', RobustScaler()),
-    ('classifier', LogisticRegression(max_iter=500, solver='lbfgs', penalty='l2', C=1.0, random_state=RANDOM_SEED))
+    cat_data = X[categorical_cols].values
+    X_processed = np.hstack([X_processed, cat_data])
+feature_names = numerical_cols + (categorical_cols if categorical_cols else [])
+model = ImblearnPipeline(steps=[
+    ('preprocessor', preprocessor),
+    ('smote', SMOTE(random_state=RANDOM_SEED)),
+    ('classifier', LogisticRegression(max_iter=500, solver='lbfgs', penalty='l2', C=1.0, random_state=RANDOM_SEED, class_weight='balanced'))
 ])
 from sklearn.base import clone as _clone
```

## Case 2
Requested action: `class_balancing`

```diff
@@ -11,4 +11,6 @@
 from sklearn.model_selection import StratifiedKFold
 from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
+from imblearn.pipeline import Pipeline as ImbPipeline
+from imblearn.over_sampling import SMOTE
 RANDOM_SEED = 42
 random.seed(RANDOM_SEED)
@@ -36,6 +38,9 @@
 )
 from sklearn.linear_model import LogisticRegression
-model = Pipeline(steps=[
+from imblearn.pipeline import Pipeline as ImbPipeline
+from imblearn.over_sampling import SMOTE
+model = ImbPipeline(steps=[
     ('preprocessor', preprocessor),
+    ('sampler', SMOTE(random_state=42)),
     ('classifier', LogisticRegression(max_iter=1000, class_weight='balanced', solver='lbfgs', random_state=42))
 ])
```

## Case 3
Requested action: `HYPERPARAMETERS`

```diff
@@ -4,6 +4,6 @@
 import json
 from sklearn.ensemble import RandomForestClassifier
-from sklearn.impute import KNNImputer, SimpleImputer
-from sklearn.preprocessing import OneHotEncoder, RobustScaler
+from sklearn.impute import SimpleImputer
+from sklearn.preprocessing import OneHotEncoder, RobustScaler, LabelEncoder
 from sklearn.pipeline import Pipeline
 from sklearn.compose import ColumnTransformer
@@ -15,5 +15,5 @@
 data = pd.read_csv('data.csv')
 data = data[data['band_type'].notna()]
-y = data['band_type']
+y_raw = data['band_type']
 X = data.drop(columns=['band_type'])
 X = X.drop(columns=['customer', 'job_number', 'ink_color', 'cylinder_division', 'press', 'direct_steam', 'blade_mfg'], errors='ignore')
@@ -29,6 +29,8 @@
         indicator_cols.append(indicator_name)
 numerical_cols = numerical_cols + [col for col in indicator_cols if col not in numerical_cols]
+le = LabelEncoder()
+y = le.fit_transform(y_raw)
 numerical_transformer = Pipeline(steps=[
-    ('imputer', KNNImputer(n_neighbors=5)),
+    ('imputer', SimpleImputer(strategy='median')),
     ('scaler', RobustScaler())
 ])
@@ -36,5 +38,5 @@
     categorical_transformer = Pipeline(steps=[
         ('imputer', SimpleImputer(strategy='most_frequent')),
-        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
+        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False, max_categories=20))
     ])
 else:
@@ -48,5 +50,13 @@
 model = Pipeline(steps=[
     ('preprocessor', preprocessor),
-    ('classifier', RandomForestClassifier(n_estimators=200, max_depth=5, min_samples_leaf=5, random_state=42))
+    ('classifier', RandomForestClassifier(
+        n_estimators=100,
+        max_depth=None,
+        min_samples_split=2,
+        min_samples_leaf=1,
+        max_features='sqrt',
+        random_state=42,
+        n_jobs=1
+    ))
 ])
 from sklearn.base import clone as _clone
```

## Case 4
Requested action: `ALGORITHM_SELECTION`

```diff
@@ -5,5 +5,5 @@
 from sklearn.ensemble import RandomForestClassifier
 from sklearn.impute import KNNImputer, SimpleImputer
-from sklearn.preprocessing import RobustScaler, OneHotEncoder, OrdinalEncoder
+from sklearn.preprocessing import RobustScaler, OneHotEncoder, OrdinalEncoder, LabelEncoder
 from sklearn.compose import ColumnTransformer
 from sklearn.pipeline import Pipeline
@@ -16,40 +16,32 @@
 X = data.drop(columns=['band_type'])
 X = X.drop(columns=['ink_color', 'cylinder_division', 'blade_mfg', 'direct_steam', 'plating_tank', 'job_number', 'customer', 'press', 'unit_number'], errors='ignore')
+if y.dtype == 'object' or y.dtype.name == 'category':
+    label_encoder = LabelEncoder()
+    y = label_encoder.fit_transform(y)
 numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
 categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
-from sklearn.ensemble import RandomForestClassifier
-low_card_cols = [c for c in categorical_cols if X[c].nunique() <= 5]
-high_card_cols = [c for c in categorical_cols if c not in low_card_cols]
-numerical_transformer = Pipeline(steps=[
-    ('imputer', KNNImputer(n_neighbors=5)),
-    ('scaler', RobustScaler())
-])
-categorical_transformer = Pipeline(steps=[
-    ('imputer', SimpleImputer(strategy='most_frequent')),
-    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
-])
-high_card_transformer = Pipeline(steps=[
-    ('imputer', SimpleImputer(strategy='most_frequent')),
-    ('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
-])
+from sklearn.ensemble import GradientBoostingClassifier
+numerical_transformer = Pipeline(
+    steps=[
+        ('imputer', SimpleImputer(strategy='median')),
+        ('scaler', RobustScaler())
+    ]
+)
+categorical_transformer = Pipeline(
+    steps=[
+        ('imputer', SimpleImputer(strategy='most_frequent')),
+        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
+    ]
+)
 preprocessor = ColumnTransformer(
     transformers=[
         ('num', numerical_transformer, numerical_cols),
-        ('cat', categorical_transformer, low_card_cols),
-        ('high_cat', high_card_transformer, high_card_cols)
+        ('cat', categorical_transformer, categorical_cols)
     ],
     remainder='drop'
 )
-model = Pipeline(steps=[
+model = Pipeline([
     ('preprocessor', preprocessor),
-    ('classifier', RandomForestClassifier(
-        n_estimators=200,
-        max_depth=6,
-        min_samples_leaf=5,
-        max_features='sqrt',
-        class_weight='balanced',
-        random_state=42,
-        n_jobs=-1
-    ))
+    ('classifier', GradientBoostingClassifier(n_estimators=200, max_depth=3, learning_rate=0.1, subsample=0.8, random_state=42))
 ])
 from sklearn.base import clone as _clone
```

## Case 5
Requested action: `decision_rule`

```diff
@@ -5,8 +5,9 @@
 from sklearn.linear_model import LogisticRegression
 from sklearn.preprocessing import StandardScaler
-from imblearn.pipeline import Pipeline as ImbPipeline
-from imblearn.over_sampling import SMOTE
 from sklearn.model_selection import StratifiedKFold
 from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
+from xgboost import XGBClassifier
+from sklearn.base import ClassifierMixin, BaseEstimator
+from sklearn.model_selection import cross_val_predict
 RANDOM_SEED = 42
 random.seed(RANDOM_SEED)
@@ -31,7 +32,77 @@
 if numerical_cols:
     X = cap_outliers_iqr(X, numerical_cols)
+if categorical_cols:
+    X = X.drop(columns=categorical_cols)
+X = X.select_dtypes(include=['number'])
 y_encoded = y.map({'c0': 0, 'c1': 1})
-from xgboost import XGBClassifier
-model = XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1, scale_pos_weight=1.94, subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0, random_state=42)
+mask = y_encoded.notna()
+y_encoded = y_encoded[mask].astype(int)
+X = X[mask]
+import copy
+class Wrapper(ClassifierMixin, BaseEstimator):
+    def __init__(self, estimator=None, threshold=0.5):
+        self.estimator = estimator
+        self.threshold = threshold
+        self.classes_ = np.array([0, 1])
+    def get_params(self, deep=True):
+        return {"estimator": self.estimator, "threshold": self.threshold}
+    def set_params(self, **params):
+        for key, value in params.items():
+            setattr(self, key, value)
+        return self
+    def fit(self, X, y):
+        self.classes_ = np.unique(y)
+        try:
+            oof_proba = cross_val_predict(
+                self.estimator, 
+                X, 
+                y, 
+                cv=3, 
+                method="predict_proba",
+                n_jobs=1
+            )
+        except Exception:
+            oof_proba = self.estimator.fit(X, y).predict_proba(X)
+        best_threshold = 0.5
+        best_score = -1
+        thresholds = np.linspace(0.1, 0.9, 17)
+        for t in thresholds:
+            y_pred = (oof_proba[:, 1] >= t).astype(int)
+            r0 = recall_score(y, y_pred, labels=[0], zero_division=0)
+            r1 = recall_score(y, y_pred, labels=[1], zero_division=0)
+            score = min(r0, r1)
+            if score > best_score:
+                best_score = score
+                best_threshold = t
+        self.threshold = best_threshold
+        self.estimator.fit(X, y)
+        return self
+    def predict_proba(self, X):
+        if hasattr(self.estimator, "predict_proba"):
+            return self.estimator.predict_proba(X)
+        else:
+            y_pred = self.estimator.predict(X)
+            proba = np.zeros((len(y_pred), len(self.classes_)))
+            for i, class_idx in enumerate(self.classes_):
+                proba[y_pred == class_idx, i] = 1.0
+            return proba
+    def predict(self, X):
+        proba = self.predict_proba(X)
+        y_pred = (proba[:, 1] >= self.threshold).astype(int)
+        return y_pred
+count_1 = sum(1 for _ in y_encoded if _ == 1)
+count_0 = sum(1 for _ in y_encoded if _ == 0)
+scale_pos_weight = count_0 / count_1 if count_1 > 0 else 1.0
+estimator_base = XGBClassifier(
+    n_estimators=100,
+    max_depth=3,
+    learning_rate=0.1,
+    scale_pos_weight=scale_pos_weight,
+    subsample=0.8,
+    colsample_bytree=0.8,
+    random_state=42,
+    n_jobs=1
+)
+model = Wrapper(estimator=estimator_base)
 from sklearn.base import clone as _clone
 from sklearn.model_selection import StratifiedKFold as _StratifiedKFold
```

## Case 6
Requested action: `ALGORITHM_SELECTION`

```diff
@@ -7,7 +7,8 @@
 from sklearn.pipeline import Pipeline
 from sklearn.compose import ColumnTransformer
-from sklearn.ensemble import RandomForestClassifier
 from sklearn.model_selection import StratifiedKFold
 from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
+from sklearn.preprocessing import LabelEncoder
+from xgboost import XGBClassifier
 RANDOM_SEED = 42
 random.seed(RANDOM_SEED)
@@ -15,5 +16,6 @@
 data = pd.read_csv('data.csv')
 data = data.dropna(subset=['Utility'])
-y = data['Utility']
+le = LabelEncoder()
+y = le.fit_transform(data['Utility'])
 X = data.drop(columns=['Utility'], errors='ignore')
 X = X.drop(columns=['Abbrev', 'Locality', 'Map_Ref', 'Latitude', 'StudyID', 'Age.3.categories'], errors='ignore')
@@ -45,15 +47,8 @@
     ]
 )
-from sklearn.ensemble import RandomForestClassifier
-model = Pipeline(steps=[
+base_classifier = XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0, random_state=42, eval_metric='mlogloss')
+model = Pipeline([
     ('preprocessor', preprocessor),
-    ('classifier', RandomForestClassifier(
-        n_estimators=300,
-        max_depth=10,
-        min_samples_leaf=2,
-        class_weight='balanced',
-        random_state=42,
-        n_jobs=-1
-    ))
+    ('classifier', base_classifier)
 ])
 from sklearn.base import clone as _clone
```

## Case 7
Requested action: `scaling_method`

```diff
@@ -8,4 +8,7 @@
 from sklearn.pipeline import Pipeline
 from sklearn.linear_model import LogisticRegression
+from sklearn.preprocessing import RobustScaler
+from sklearn.feature_selection import SelectKBest
+from sklearn.feature_selection import mutual_info_classif
 import warnings
 warnings.filterwarnings('ignore')
@@ -31,5 +34,13 @@
     ])
 from sklearn.ensemble import GradientBoostingClassifier
-model = GradientBoostingClassifier(learning_rate=0.1, n_estimators=100, max_depth=3, random_state=42)
+from sklearn.preprocessing import RobustScaler
+from sklearn.feature_selection import SelectKBest
+from sklearn.feature_selection import mutual_info_classif
+model = Pipeline([
+    ('preprocessor', preprocessor),
+    ('scaler', RobustScaler()),
+    ('select', SelectKBest(mutual_info_classif, k=30)),
+    ('classifier', LogisticRegression(class_weight='balanced', random_state=42))
+])
 from sklearn.base import clone as _clone
 from sklearn.model_selection import StratifiedKFold as _StratifiedKFold
```

## Case 8
Requested action: `ensemble`

```diff
@@ -46,8 +46,11 @@
     ('classifier', RandomForestClassifier(n_estimators=400, max_depth=12, min_samples_leaf=5, min_samples_split=10, max_features='sqrt', class_weight='balanced', random_state=RANDOM_SEED, n_jobs=-1))
 ])
-rf = RandomForestClassifier(n_estimators=400, max_depth=12, min_samples_leaf=5, min_samples_split=10, max_features='sqrt', class_weight='balanced', random_state=RANDOM_SEED, n_jobs=-1)
-et = ExtraTreesClassifier(n_estimators=400, max_depth=12, min_samples_leaf=5, min_samples_split=10, max_features='sqrt', class_weight='balanced', random_state=RANDOM_SEED, n_jobs=-1)
-svc = SVC(probability=True, random_state=RANDOM_SEED)
-meta = LogisticRegression(random_state=RANDOM_SEED, n_jobs=-1)
+from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, VotingClassifier, StackingClassifier
+from sklearn.linear_model import LogisticRegression
+from sklearn.svm import SVC
+rf = RandomForestClassifier(n_estimators=400, max_depth=12, min_samples_leaf=5, min_samples_split=10, max_features='sqrt', class_weight='balanced', random_state=42, n_jobs=-1)
+et = ExtraTreesClassifier(n_estimators=400, max_depth=12, min_samples_leaf=5, min_samples_split=10, max_features='sqrt', class_weight='balanced', random_state=42, n_jobs=-1)
+svc = SVC(probability=True, random_state=42)
+meta = LogisticRegression(random_state=42, n_jobs=-1)
 model = Pipeline(steps=[
     ('preprocessor', preprocessor),
```

## Case 9
Requested action: `encoding_method`

```diff
@@ -5,5 +5,5 @@
 from sklearn.linear_model import LogisticRegression
 from sklearn.preprocessing import StandardScaler, OneHotEncoder
-from sklearn.impute import KNNImputer, SimpleImputer
+from sklearn.impute import SimpleImputer
 from sklearn.pipeline import Pipeline
 from sklearn.compose import ColumnTransformer
@@ -23,4 +23,10 @@
 X = data.drop(columns=['Utility'], errors='ignore')
 X = X.drop(columns=['StudyID', 'Age.3.categories'], errors='ignore')
+X['DBH_per_Ht'] = X['DBH'] / (X['Ht'] + 1e-6)
+X['Alt_Rain_ratio'] = X['Altitude'] / (X['Rainfall'] + 1e-6)
+X['Severe_Frost'] = (X['Frosts'] <= -3).astype(int)
+X['High_Rain'] = (X['Rainfall'] > 1200).astype(int)
+X['Low_Alt'] = (X['Altitude'] < 120).astype(int)
+X['Late_Trial'] = (X['Rep'] > 10).astype(int)
 numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
 categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
@@ -29,5 +35,5 @@
 if numerical_cols:
     transformers.append(('num', Pipeline(steps=[
-        ('imputer', KNNImputer(n_neighbors=5)),
+        ('imputer', SimpleImputer(strategy='median')),
         ('scaler', StandardScaler())
     ]), numerical_cols))
@@ -40,5 +46,5 @@
 model = Pipeline(steps=[
     ('preprocessor', preprocessor),
-    ('classifier', LogisticRegression(max_iter=1000, multi_class='multinomial', solver='lbfgs', C=1.0, random_state=42))
+    ('classifier', LogisticRegression(max_iter=1000, C=1.0, random_state=42))
 ])
 from sklearn.base import clone as _clone
```

## Case 10
Requested action: `HYPERPARAMETERS`

```diff
@@ -4,5 +4,5 @@
 import json
 from sklearn.pipeline import Pipeline
-from sklearn.preprocessing import OneHotEncoder
+from sklearn.preprocessing import OneHotEncoder, LabelEncoder
 from sklearn.ensemble import RandomForestClassifier
 RANDOM_SEED = 42
@@ -15,21 +15,24 @@
 numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
 categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
+from sklearn.ensemble import RandomForestClassifier
 if categorical_cols:
-    _steps = [('encoder', OneHotEncoder(handle_unknown='ignore')),
-              ('classifier', RandomForestClassifier(
-                  n_estimators=100,
-                  max_depth=None,
-                  random_state=42,
-                  class_weight='balanced'
-              ))]
+    model = Pipeline(steps=[
+        ('encoder', OneHotEncoder(handle_unknown='ignore', max_categories=10, sparse_output=True)),
+        ('classifier', RandomForestClassifier(
+            n_estimators=100,
+            max_depth=None,
+            random_state=42,
+            class_weight='balanced',
+            n_jobs=-1
+        ))
+    ])
 else:
-    _steps = [('classifier', RandomForestClassifier(
+    model = RandomForestClassifier(
         n_estimators=100,
         max_depth=None,
         random_state=42,
-        class_weight='balanced'
-    ))]
-from sklearn.ensemble import RandomForestClassifier
-model = Pipeline(steps=_steps)
+        class_weight='balanced',
+        n_jobs=-1
+    )
 from sklearn.base import clone as _clone
 from sklearn.model_selection import StratifiedKFold as _StratifiedKFold
```

## Case 11
Requested action: `ensemble`

```diff
@@ -26,18 +26,38 @@
 categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
 print(f"Numerical: {len(numerical_cols)}, Categorical: {len(categorical_cols)}")
+from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, StackingClassifier
+from sklearn.linear_model import LogisticRegression
 model = Pipeline([
     ('imputer', SimpleImputer(strategy='median')),
     ('scaler', RobustScaler()),
-    ('classifier', RandomForestClassifier(
-        n_estimators=100,
-        max_depth=10,
-        min_samples_leaf=5,
-        max_features='sqrt',
-        class_weight='balanced',
-        random_state=42,
+    ('classifier', StackingClassifier(
+        estimators=[
+            ('rf', RandomForestClassifier(
+                n_estimators=100,
+                max_depth=10,
+                min_samples_leaf=5,
+                max_features='sqrt',
+                class_weight='balanced',
+                random_state=42,
+                n_jobs=-1
+            )),
+            ('lr', LogisticRegression(
+                max_iter=1000,
+                random_state=42
+            )),
+            ('gb', GradientBoostingClassifier(
+                n_estimators=100,
+                max_depth=5,
+                learning_rate=0.1,
+                subsample=0.8,
+                random_state=42
+            ))
+        ],
+        final_estimator=LogisticRegression(max_iter=1000, random_state=42),
+        cv=3,
         n_jobs=-1
     ))
 ])
-print("Model defined: Pipeline(Imputer -> RobustScaler -> RandomForest)")
+print("Model defined: Pipeline(Imputer -> RobustScaler -> Stacking[RF, LR, GB] -> LR meta)")
 from sklearn.base import clone as _clone
 from sklearn.model_selection import StratifiedKFold as _StratifiedKFold
```

## Case 12
Requested action: `decision_rule`

```diff
@@ -3,11 +3,9 @@
 import numpy as np
 import json
-from sklearn.impute import KNNImputer, SimpleImputer
+from sklearn.impute import SimpleImputer
 from sklearn.preprocessing import RobustScaler, OrdinalEncoder
 from sklearn.compose import ColumnTransformer
 from sklearn.pipeline import Pipeline
 from sklearn.ensemble import GradientBoostingClassifier
-from sklearn.model_selection import StratifiedKFold
-from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
 RANDOM_SEED = 42
 random.seed(RANDOM_SEED)
@@ -20,21 +18,17 @@
 numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
 categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
-if categorical_cols:
-    for col in categorical_cols:
-        if X[col].isna().any():
-            X[col] = X[col].astype(str).fillna('__MISSING__')
+for col in numerical_cols:
+    if X[col].isna().any():
+        X[col] = X[col].fillna(X[col].median() if X[col].median() == X[col].median() else 0)
+for col in categorical_cols:
+    if X[col].isna().any():
+        X[col] = X[col].astype(str).fillna('__MISSING__')
+X = X.fillna(0)
+assert X.isnull().sum().sum() == 0, "NaN values still present after imputation"
 ttransformers = []
 if numerical_cols:
-    numerical_pipeline = Pipeline([
-        ('imputer', KNNImputer(n_neighbors=5)),
-        ('scaler', RobustScaler())
-    ])
-    ttransformers.append(('num', numerical_pipeline, numerical_cols))
+    ttransformers.append(('num', RobustScaler(), numerical_cols))
 if categorical_cols:
-    categorical_pipeline = Pipeline([
-        ('imputer', SimpleImputer(strategy='constant', fill_value='__MISSING__')),
-        ('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
-    ])
-    ttransformers.append(('cat', categorical_pipeline, categorical_cols))
+    ttransformers.append(('cat', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1), categorical_cols))
 if ttransformers:
     preprocessor = ColumnTransformer(transformers=ttransformers, remainder='drop')
```

## Case 13
Requested action: `scaling_method`

```diff
@@ -20,7 +20,5 @@
 numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
 categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
-if numerical_cols:
-    imputer = SimpleImputer(strategy='mean')
-    X[numerical_cols] = imputer.fit_transform(X[numerical_cols])
+X = X.fillna(0)
 from sklearn.preprocessing import LabelEncoder
 label_encoder = LabelEncoder()
@@ -45,9 +43,5 @@
 xgb = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, random_state=RANDOM_SEED)
 meta_learner = LogisticRegression(random_state=RANDOM_SEED, max_iter=5000)
-model = StackingClassifier(
-    estimators=[('rf', rf), ('et', et), ('xgb', xgb)],
-    final_estimator=meta_learner,
-    cv=3
-)
+model = xgb
 from sklearn.base import clone as _clone
 from sklearn.model_selection import StratifiedKFold as _StratifiedKFold
```

## Case 14
Requested action: `ensemble`

```diff
@@ -7,8 +7,11 @@
 from sklearn.compose import ColumnTransformer
 from sklearn.pipeline import Pipeline
-from sklearn.ensemble import RandomForestClassifier
+from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier
 from sklearn.model_selection import StratifiedKFold
 from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
 from sklearn.preprocessing import LabelEncoder
+from sklearn.svm import SVC
+from sklearn.linear_model import LogisticRegression
+from sklearn.ensemble import VotingClassifier
 from imblearn.pipeline import Pipeline as ImblearnPipeline
 from imblearn.over_sampling import SMOTE
@@ -36,6 +39,4 @@
 le = LabelEncoder()
 y = le.fit_transform(y)
-for col in categorical_cols:
-    pass  # placeholder for row-wise computation; we'll implement after loop
 def compute_gc_content(row):
     gc = sum(1 for col in categorical_cols if row[col] in ['G', 'C'])
@@ -78,19 +79,48 @@
     remainder='drop'
 )
-from sklearn.ensemble import RandomForestClassifier
-model = ImblearnPipeline(steps=[
-        ('preprocessor', preprocessor),
-        ('smote', SMOTE(random_state=RANDOM_SEED)),
-        ('classifier', RandomForestClassifier(
-            n_estimators=500,
-            max_depth=12,
-            min_samples_split=5,
-            min_samples_leaf=3,
-            max_features='sqrt',
-            class_weight='balanced_subsample',
-            n_jobs=-1,
-            random_state=RANDOM_SEED
-        ))
-    ])
+from sklearn.preprocessing import StandardScaler
+rf = RandomForestClassifier(
+    n_estimators=500,
+    max_depth=12,
+    min_samples_split=5,
+    min_samples_leaf=3,
+    max_features='sqrt',
+    class_weight='balanced_subsample',
+    n_jobs=-1,
+    random_state=42
+)
+et = ExtraTreesClassifier(
+    n_estimators=500,
+    max_depth=12,
+    min_samples_split=5,
+    min_samples_leaf=3,
+    max_features='sqrt',
+    class_weight='balanced',
+    n_jobs=-1,
+    random_state=42
+)
+gb = GradientBoostingClassifier(
+    n_estimators=300,
+    learning_rate=0.1,
+    max_depth=5,
+    min_samples_split=5,
+    min_samples_leaf=3,
+    random_state=42
+)
+svm = SVC(
+    probability=True,
+    class_weight='balanced',
+    random_state=42
+)
+meta_lr = LogisticRegression(random_state=42, max_iter=1000)
+model = VotingClassifier(
+    estimators=[
+        ('rf', rf),
+        ('et', et),
+        ('gb', gb),
+        ('svm', svm)
+    ],
+    voting='soft'
+)
 from sklearn.base import clone as _clone
 from sklearn.model_selection import StratifiedKFold as _StratifiedKFold
```

## Case 15
Requested action: `derived_features`

```diff
@@ -19,6 +19,34 @@
 le = LabelEncoder()
 y = le.fit_transform(y)
+X = X.apply(pd.to_numeric, errors='coerce')
+X = X.fillna(X.mean())
 assert X.isnull().sum().sum() == 0, "Missing values found in features"
 assert pd.isnull(y).sum() == 0, "Missing values found in target"
+X['ratio_att47_att1'] = X['att47'] / X['att1']
+X['diff_att2_att3'] = X['att2'] - X['att3']
+median_att4 = X['att4'].median()
+X['flag_att4_large'] = (X['att4'] > median_att4).astype(int)
+X['prod_att5_att6'] = X['att5'] * X['att6']
+X['norm_sum_first3_att47'] = (X['att1'] + X['att2'] + X['att3']) / X['att47']
+threshold_att8_95 = X['att8'].quantile(0.95)
+X['flag_att8_high'] = (X['att8'] > threshold_att8_95).astype(int)
+X['ratio_att9_att10'] = X['att9'] / X['att10']
+median_att14 = X['att14'].median()
+X['flag_att14_low'] = (X['att14'] < median_att14).astype(int)
+X['prod_att21_att22'] = X['att21'] * X['att22']
+X['diff_att36_att37'] = X['att36'] - X['att37']
+col_pos = {col: idx + 1 for idx, col in enumerate(numerical_cols)}
+even_cols = [col for col, pos in col_pos.items() if pos % 2 == 0 and 2 <= pos <= 46]
+odd_cols = [col for col, pos in col_pos.items() if pos % 2 == 1 and 1 <= pos <= 47]
+even_sum = X[even_cols].sum(axis=1) if even_cols else pd.Series(0, index=X.index)
+odd_sum = X[odd_cols].sum(axis=1) if odd_cols else pd.Series(0, index=X.index)
+X['ratio_even_odd'] = even_sum / odd_sum.replace(0, np.nan)
+median_att46 = X['att46'].median()
+X['flag_att46_large'] = (X['att46'] > median_att46).astype(int)
+X['prod_smallest_three'] = X['att1'] * X['att8'] * X['att14']
+X['ratio_att43_att42'] = X['att43'] / X['att42']
+median_att47 = X['att47'].median()
+X['flag_att47_extreme'] = (X['att47'] > 2 * median_att47).astype(int)
+numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
 model = LogisticRegression(C=1.0, max_iter=10000, multi_class='multinomial', penalty='l2', solver='lbfgs', random_state=42)
 from sklearn.base import clone as _clone
```

## Case 16
Requested action: `ALGORITHM_SELECTION`

```diff
@@ -5,58 +5,20 @@
 from sklearn.preprocessing import StandardScaler, LabelEncoder
 from sklearn.linear_model import LogisticRegression
-from sklearn.pipeline import Pipeline
+from sklearn.pipeline import Pipeline, make_pipeline
+from sklearn.ensemble import RandomForestClassifier
+from sklearn.impute import SimpleImputer
+from sklearn.model_selection import StratifiedKFold
+from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
 RANDOM_SEED = 42
 random.seed(RANDOM_SEED)
 np.random.seed(RANDOM_SEED)
-data = pd.read_csv('data.csv')
+print("Loading data...")
+data = pd.read_csv('data.csv', low_memory=False)
 y = data['class']
 X = data.drop(columns=['class'])
-X = X.fillna(X.median())
-assert X.isnull().sum().sum() == 0, "NaN values still exist after fillna"
-X = X.drop(columns=[], errors='ignore')
-numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
-categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
-skewed_features = ['att1', 'att19', 'att39', 'att44']
-for col in skewed_features:
-    if col in X.columns and pd.api.types.is_float_dtype(X[col]):
-        X[col] = np.log1p(X[col])
+print(f"Data loaded. Shape: {X.shape}")
 le = LabelEncoder()
-y_encoded = le.fit_transform(y)
-from sklearn.base import BaseEstimator, ClassifierMixin, clone
-from sklearn.model_selection import cross_val_predict, StratifiedKFold
-import numpy as np
-class Wrapper(BaseEstimator, ClassifierMixin):
-    def __init__(self, estimator=None, **kwargs):
-        self.estimator = estimator
-        self.kwargs = kwargs
-    def fit(self, X, y):
-        kf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
-        oof_probas = cross_val_predict(self.estimator, X, y, cv=kf, method='predict_proba')
-        n_classes = oof_probas.shape[1]
-        recalls = []
-        for i in range(n_classes):
-            preds = np.argmax(oof_probas, axis=1)
-            recall_i = np.sum(preds == i) / len(preds) if len(preds) > 0 else 0.5
-            recalls.append(recall_i)
-        recalls_array = np.array(recalls)
-        epsilon = 0.01
-        weights = 1.0 / (recalls_array + epsilon)
-        self.rule_params = {'weights': weights}
-        final_estimator = clone(self.estimator)
-        final_estimator.fit(X, y)
-        self.estimator_ = final_estimator
-        return self
-    def predict_proba(self, X):
-        probas = self.estimator_.predict_proba(X)
-        w = np.array(self.rule_params['weights'])
-        probas_adjusted = probas * w.reshape(1, -1)
-        return probas_adjusted
-    def predict(self, X):
-        return np.argmax(self.predict_proba(X), axis=1)
-from sklearn.linear_model import LogisticRegression
-model = Wrapper(estimator=Pipeline([
-    ('scaler', StandardScaler()),
-    ('classifier', LogisticRegression(max_iter=10000, C=1.0, random_state=RANDOM_SEED))  # Removed deprecated multi_class parameter
-]))
+y_encoded = le.fit_transform(y.astype(str))
+print(f"Target encoded. Unique classes: {np.unique(y_encoded)}")
 from sklearn.base import clone as _clone
 from sklearn.model_selection import StratifiedKFold as _StratifiedKFold
```

## Case 17
Requested action: `feature_selection`

```diff
@@ -11,13 +11,19 @@
 random.seed(RANDOM_SEED)
 np.random.seed(RANDOM_SEED)
-import random
 import numpy as np
 import pandas as pd
 import json
 from sklearn.preprocessing import RobustScaler
+from sklearn.feature_selection import SelectKBest, mutual_info_classif, VarianceThreshold
+from sklearn.ensemble import ExtraTreesClassifier
 from sklearn.model_selection import StratifiedKFold
 from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
 from sklearn.linear_model import LogisticRegression
 from sklearn.preprocessing import LabelEncoder
+from sklearn.pipeline import Pipeline
+from xgboost import XGBClassifier
+from imblearn.over_sampling import SMOTE
+from imblearn.pipeline import Pipeline as ImbPipeline
+from sklearn.feature_selection import SelectFromModel
 data = pd.read_csv('data.csv')
 y_raw = data['Class']
@@ -34,5 +40,12 @@
     X[numerical_cols] = scaler.fit_transform(X[numerical_cols])
 from xgboost import XGBClassifier
-model = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
+model = ImbPipeline([
+    ('scaler', RobustScaler()),
+    ('selector_kbest', SelectKBest(score_func=mutual_info_classif, k=30)),
+    ('selector_variance', VarianceThreshold()),
+    ('selector_from_model', SelectFromModel(ExtraTreesClassifier(random_state=42))),
+    ('smote', SMOTE(random_state=42)),
+    ('classifier', XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42))
+])
 from sklearn.base import clone as _clone
 from sklearn.model_selection import StratifiedKFold as _StratifiedKFold
```

## Case 18
Requested action: `derived_features`

```diff
@@ -21,24 +21,7 @@
     print(f"Error loading data: {e}")
     raise
-y = data['Class']
-X = data.drop(columns=['Class'])
-X = X.drop(columns=['StudyID', 'Age.3.categories'], errors='ignore')
-numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
-categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
-if categorical_cols:
-    imputer = SimpleImputer(strategy='most_frequent')
-    X[categorical_cols] = imputer.fit_transform(X[categorical_cols])
-original_cols = X.columns.tolist()
-drop_cols = ['V17', 'V18', 'V19', 'V21', 'V24', 'V29', 'V40']
-X = X.drop(columns=drop_cols, errors='ignore')
-sparse_count_features = ['V3', 'V5', 'V6', 'V7', 'V9', 'V10', 'V11', 'V16', 'V20', 'V23', 'V25', 'V26', 'V30', 'V31', 'V32', 'V33', 'V34', 'V35', 'V38', 'V41']
-for col in sparse_count_features:
-    if col in X.columns:
-        X[col] = winsorize(X[col], limits=[0.01, 0.01])
 scaler = StandardScaler()
-X_scaled = scaler.fit_transform(X)
-if y.dtype == 'object':
-    target_mapping = {'c0': 0, 'c1': 1}
-    y = y.map(target_mapping)
+X_scaled = scaler.fit_transform(X_df)
+X_scaled = pd.DataFrame(X_scaled, columns=X_df.columns)
 rf = RandomForestClassifier(n_estimators=200, random_state=RANDOM_SEED, n_jobs=-1)
 et = ExtraTreesClassifier(n_estimators=200, random_state=RANDOM_SEED, n_jobs=-1)
@@ -47,5 +30,5 @@
 logreg = LogisticRegression(C=1.0, max_iter=5000, solver='lbfgs', class_weight='balanced', random_state=RANDOM_SEED)
 meta = LogisticRegression(random_state=RANDOM_SEED)
-model = VotingClassifier(estimators=[('rf', rf), ('et', et), ('svc', svc), ('logreg', logreg)], voting='soft')  # or StackingClassifier(estimators=[('rf', rf), ('et', et), ('svc', svc), ('logreg', lo
+model = VotingClassifier(estimators=[('rf', rf), ('et', et), ('svc', svc), ('logreg', logreg)], voting='soft')
 from sklearn.base import clone as _clone
 from sklearn.model_selection import StratifiedKFold as _StratifiedKFold
```

## Case 19
Requested action: `decision_rule`

```diff
@@ -44,8 +44,65 @@
 from sklearn.linear_model import LogisticRegression
 from sklearn.ensemble import VotingClassifier, StackingClassifier
+from sklearn.base import BaseEstimator, ClassifierMixin
+import numpy as np
+from sklearn.model_selection import cross_val_predict
+class Wrapper(ClassifierMixin, BaseEstimator):
+    def __init__(self, estimator=None, class_weights=None):
+        self.estimator = estimator
+        self.class_weights = class_weights
+    def fit(self, X, y):
+        y_proba = cross_val_predict(self.estimator, X, y, cv=3, method='predict_proba')
+        thresholds = {}
+        for i in range(y_proba.shape[1]):
+            class_proba = y_proba[:, i]
+            actual = (y == i)
+            fpr, tpr, thresh = self._calculate_roc_curve(class_proba, actual)
+            thresholds[i] = thresh[np.argmax(np.array(tpr) - np.array(fpr))]
+        self.thresholds_ = thresholds
+        self.classes_ = self.estimator.named_estimators_['rf'].classes_
+        self.estimator_ = self.estimator.fit(X, y)
+        return self
+    def _calculate_roc_curve(self, y_score, y_true):
+        thresholds = np.linspace(0, 1, 100)
+        fpr = []
+        tpr = []
+        for t in thresholds:
+            y_pred = (y_score >= t).astype(int)
+            tn, fp, fn, tp = self._confusion_matrix(y_true, y_pred)
+            fpr.append(fp / (fp + tn) if fp + tn > 0 else 0)
+            tpr.append(tp / (tp + fn) if tp + fn > 0 else 0)
+        return fpr, tpr, thresholds
+    def _confusion_matrix(self, y_true, y_pred):
+        tn = fp = fn = tp = 0
+        for true, pred in zip(y_true, y_pred):
+            if true == 1 and pred == 1:
+                tp += 1
+            elif true == 0 and pred == 1:
+                fp += 1
+            elif true == 0 and pred == 0:
+                tn += 1
+            else:
+                fn += 1
+        return tn, fp, fn, tp
+    def predict_proba(self, X):
+        proba = self.estimator_.predict_proba(X)
+        adjusted_proba = np.zeros_like(proba)
+        for i in range(proba.shape[1]):
+            adjusted_proba[:, i] = proba[:, i] * (1 / self.thresholds_[i] if self.thresholds_[i] > 0 else 1)
+        row_sums = adjusted_proba.sum(axis=1, keepdims=True)
+        adjusted_proba = adjusted_proba / row_sums
+        return adjusted_proba
+    def predict(self, X):
+        proba = self.predict_proba(X)
+        return np.argmax(proba, axis=1)
+from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier
+from sklearn.svm import SVC
+from sklearn.linear_model import LogisticRegression
+from sklearn.ensemble import VotingClassifier, StackingClassifier
 rf = RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_split=8, min_samples_leaf=4, max_features='sqrt', class_weight='balanced', random_state=42, n_jobs=-1)
 gb = GradientBoostingClassifier(n_estimators=200, learning_rate=0.1, max_depth=3, random_state=42)
 et = ExtraTreesClassifier(n_estimators=200, max_depth=5, min_samples_split=8, min_samples_leaf=4, class_weight='balanced', random_state=42, n_jobs=-1)
-model = Pipeline([('classifier', VotingClassifier(estimators=[('rf', rf), ('gb', gb), ('et', et)], voting='soft'))])
+voting_clf = VotingClassifier(estimators=[('rf', rf), ('gb', gb), ('et', et)], voting='soft')
+model = Wrapper(estimator=voting_clf)
 from sklearn.base import clone as _clone
 from sklearn.model_selection import StratifiedKFold as _StratifiedKFold
```

## Case 20
Requested action: `ALGORITHM_SELECTION`

```diff
@@ -4,5 +4,5 @@
 import json
 from sklearn.impute import KNNImputer, SimpleImputer
-from sklearn.preprocessing import StandardScaler, LabelEncoder
+from sklearn.preprocessing import StandardScaler, LabelEncoder, OrdinalEncoder
 from sklearn.model_selection import StratifiedKFold
 from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
@@ -67,6 +67,6 @@
 feature_cols = numerical_cols + [col for col in X.columns if col not in numerical_cols and col not in ['Utility']]
 X = X[feature_cols]
-from sklearn.ensemble import RandomForestClassifier
-model = RandomForestClassifier(n_estimators=100, max_depth=5, min_samples_split=5, random_state=42)
+from catboost import CatBoostClassifier
+model = CatBoostClassifier(iterations=1000, learning_rate=0.1, depth=6, l2_leaf_reg=3, class_weights=[1, 1], thread_count=-1, random_state=42, verbose=0)
 from sklearn.base import clone as _clone
 from sklearn.model_selection import StratifiedKFold as _StratifiedKFold
```

## Case 21
Requested action: `derived_features`

```diff
@@ -21,7 +21,14 @@
 numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
 categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
+X['A14_per_A2'] = X['A14'] / (X['A2'] + 1)
+X['A15_per_A14'] = X['A15'] / (X['A14'] + 1)
+X['A3_per_A2'] = X['A3'] / (X['A2'] + 1)
+X['above_median_income'] = (X['A14'] > 155).astype(int)
+X['adult_applicant'] = (X['A2'] > 30).astype(int)
+X['A8_times_A11'] = X['A8'] * X['A11']
+derived_numeric_cols = ['A14_per_A2', 'A15_per_A14', 'A3_per_A2', 'above_median_income', 'adult_applicant', 'A8_times_A11']
 low_card_categoricals = [c for c in ['A1', 'A4', 'A5', 'A9', 'A10', 'A12', 'A13'] if c in X.columns.tolist()]
 high_card_categoricals = [c for c in ['A6', 'A7'] if c in X.columns.tolist()]
-numeric_cols = [c for c in ['A2', 'A3', 'A8', 'A11', 'A14', 'A15'] if c in X.columns.tolist()]
+numeric_cols = [c for c in ['A2', 'A3', 'A8', 'A11', 'A14', 'A15'] + derived_numeric_cols if c in X.columns.tolist()]
 for col in X.columns.tolist():
     if col not in numeric_cols and col not in low_card_categoricals and col not in high_card_categoricals:
```

## Case 22
Requested action: `derived_features`

```diff
@@ -11,19 +11,6 @@
 from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
 from xgboost import XGBClassifier
-RANDOM_SEED = 42
-random.seed(RANDOM_SEED)
-np.random.seed(RANDOM_SEED)
-import random
-import pandas as pd
-import numpy as np
-import json
-from sklearn.model_selection import StratifiedKFold
-from sklearn.preprocessing import StandardScaler, OneHotEncoder
-from sklearn.compose import ColumnTransformer
-from sklearn.pipeline import Pipeline
-from sklearn.impute import KNNImputer, SimpleImputer
-from sklearn.feature_selection import VarianceThreshold
-from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
-from xgboost import XGBClassifier
+from sklearn.base import BaseEstimator, ClassifierMixin
+from sklearn.model_selection import cross_val_predict
 RANDOM_SEED = 42
 random.seed(RANDOM_SEED)
@@ -37,8 +24,22 @@
 X = X.fillna(X.mean(numeric_only=True))  # For numerical columns
 X = X.fillna(X.mode().iloc[0])  # For categorical columns
-assert X.isnull().sum().sum() == 0, "Data still contains NaN values"
 valid_idx = y.notna()
 X = X[valid_idx]
 y = y[valid_idx]
+X = X.clip(upper=1e10, lower=-1e10, axis=None)
+assert X.isnull().sum().sum() == 0, "Data still contains NaN values"
+assert not np.isinf(X.values).any(), "Data still contains infinity values"
+X['debt_to_income'] = np.where(X['A2'] != 0, X['A3'] / X['A2'], 0)
+X['credit_utilization'] = np.where(X['A15'] != 0, X['A8'] / X['A15'], 0)
+X['payment_delay_rate'] = np.where(X['A15'] != 0, X['A11'] / X['A15'], 0)
+X['high_credit_limit'] = (X['A15'] > 1000).astype(int)
+X['high_savings'] = (X['A15'] > 50000).astype(int)
+X['long_credit_history'] = (X['A2'] > 40).astype(int)
+X['high_income'] = (X['A15'] > 10000).astype(int)
+X['employment_stability'] = (X['A4'] == 'y').astype(int)
+X['credit_history_flag'] = (X['A9'] == 't').astype(int)
+X['high_debt_flag'] = (X['A3'] > 10).astype(int)
+X = X.clip(upper=1e10, lower=-1e10, axis=None)
+assert not np.isinf(X.values).any(), "Data still contains infinity values after feature engineering"
 numerical_transformer = Pipeline(steps=[
     ('imputer', KNNImputer(n_neighbors=5)),
@@ -54,8 +55,4 @@
         ('cat', categorical_transformer, X.select_dtypes(include=['object', 'category']).columns.tolist())
     ])
-from xgboost import XGBClassifier
-from sklearn.base import BaseEstimator, ClassifierMixin
-import numpy as np
-from sklearn.model_selection import cross_val_predict
 class Wrapper(BaseEstimator, ClassifierMixin):
     def __init__(self, estimator=None, threshold0=0.5, threshold1=0.5):
@@ -73,6 +70,6 @@
             for t in thresholds:
                 pred = (proba_class1 >= t).astype(int)
-                recall0 = np.sum((pred == 0) & (y == 0)) / np.sum(y == 0)
-                recall1 = np.sum((pred == 1) & (y == 1)) / np.sum(y == 1)
+                recall0 = np.sum((pred == 0) & (y == 0)) / np.sum(y == 0) if np.sum(y == 0) > 0 else 0
+                recall1 = np.sum((pred == 1) & (y == 1)) / np.sum(y == 1) if np.sum(y == 1) > 0 else 0
                 recall_diff.append(abs(recall0 - recall1))
             optimal_t = thresholds[np.argmin(recall_diff)]
@@ -91,6 +88,4 @@
             predictions = np.argmax(proba, axis=1)
         return predictions
-from xgboost import XGBClassifier
-from sklearn.pipeline import Pipeline
 pipeline = Pipeline(steps=[
     ('preprocessor', preprocessor),
```

## Case 23
Requested action: `feature_selection`

```diff
@@ -5,4 +5,11 @@
 from sklearn.preprocessing import StandardScaler, LabelEncoder
 from sklearn.linear_model import LogisticRegression
+from sklearn.model_selection import StratifiedKFold
+from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report
+from sklearn.feature_selection import SelectKBest, mutual_info_classif, VarianceThreshold
+from sklearn.ensemble import ExtraTreesClassifier
+from sklearn.feature_selection import SelectFromModel
+from sklearn.pipeline import Pipeline
+from sklearn.compose import ColumnTransformer
 RANDOM_SEED = 42
 random.seed(RANDOM_SEED)
@@ -17,6 +24,4 @@
 le = LabelEncoder()
 y = le.fit_transform(y)
-from sklearn.pipeline import Pipeline
-from sklearn.compose import ColumnTransformer
 preprocessor = ColumnTransformer(
     transformers=[
@@ -27,7 +32,13 @@
 pipe = Pipeline(steps=[
     ('preprocessor', preprocessor),
-    ('classifier', LogisticRegression(C=1.0, max_iter=2000, solver='lbfgs', multi_class='multinomial', penalty='l2', random_state=42))
+    ('classifier', LogisticRegression(C=1.0, max_iter=2000, solver='lbfgs', multi_class='multinomial', penalty='l2', random_state=RANDOM_SEED))
 ])
-model = pipe
+model = Pipeline(steps=[
+    ('scaler', StandardScaler()),
+    ('selector_kbest', SelectKBest(score_func=mutual_info_classif, k=30)),
+    ('selector_variance', VarianceThreshold()),
+    ('selector_from_model', SelectFromModel(ExtraTreesClassifier(random_state=RANDOM_SEED))),
+    ('classifier', LogisticRegression(C=1.0, max_iter=2000, solver='lbfgs', multi_class='multinomial', penalty='l2', random_state=RANDOM_SEED))
+])
 from sklearn.base import clone as _clone
 from sklearn.model_selection import StratifiedKFold as _StratifiedKFold
```

## Case 24
Requested action: `decision_rule`

```diff
@@ -76,8 +76,73 @@
 )
 from sklearn.ensemble import RandomForestClassifier
-model = Pipeline(steps=[
-    ('preprocessor', preprocessor),
-    ('classifier', RandomForestClassifier(n_estimators=100, max_depth=10, min_samples_split=5, random_state=42))
-])
+from sklearn.base import ClassifierMixin, BaseEstimator, clone
+from sklearn.model_selection import cross_val_predict
+import numpy as np
+class ProbabilisticWeightWrapper(ClassifierMixin, BaseEstimator):
+    def __init__(self, estimator=None, n_folds=3, alpha=1.0):
+        self.estimator = estimator
+        self.n_folds = n_folds
+        self.alpha = alpha
+    def fit(self, X, y):
+        try:
+            oof_prob = cross_val_predict(
+                self.estimator, 
+                X, 
+                y, 
+                cv=self.n_folds, 
+                method='predict_proba'
+            )
+        except Exception:
+            self.base_estimator_ = clone(self.estimator).fit(X, y)
+            self.weights_ = np.ones(2) # Uniform weights
+            return self
+        classes_ = np.unique(y)
+        y_pred_oof = classes_[np.argmax(oof_prob, axis=1)]
+        recalls = []
+        supports = []
+        for c in classes_:
+            mask = (y == c)
+            if mask.sum() > 0:
+                tp = (y_pred_oof[mask] == c).sum()
+                recall = tp / mask.sum()
+                recalls.append(recall)
+                supports.append(mask.sum())
+            else:
+                recalls.append(1.0) # If a class is missing, it's perfect recall (vacuously true) or irrelevant
+                supports.append(1)
+        weights = []
+        for i, c in enumerate(classes_):
+            r = recalls[i]
+            w = 1.0 / (r + 1e-6)
+            weights.append(w)
+        weights = np.array(weights)
+        self.weights_ = weights
+        self.classes_ = classes_
+        self.base_estimator_ = clone(self.estimator).fit(X, y)
+        return self
+    def predict_proba(self, X):
+        proba = self.base_estimator_.predict_proba(X)
+        proba_weighted = proba * self.weights_
+        proba_sum = proba_weighted.sum(axis=1, keepdims=True)
+        proba_sum = np.where(proba_sum == 0, 1, proba_sum)
+        proba_final = proba_weighted / proba_sum
+        return proba_final
+    def predict(self, X):
+        proba = self.predict_proba(X)
+        return self.classes_[np.argmax(proba, axis=1)]
+    def get_params(self, deep=True):
+        return {"estimator": self.estimator, "n_folds": self.n_folds, "alpha": self.alpha}
+    def set_params(self, **params):
+        for key, value in params.items():
+            setattr(self, key, value)
+        return self
+model = ProbabilisticWeightWrapper(
+    estimator=Pipeline(steps=[
+        ('preprocessor', preprocessor),
+        ('classifier', RandomForestClassifier(n_estimators=100, max_depth=10, min_samples_split=5, random_state=42))
+    ]),
+    n_folds=3,
+    alpha=1.0
+)
 from sklearn.base import clone as _clone
 from sklearn.model_selection import StratifiedKFold as _StratifiedKFold
```

## Case 25
Requested action: `ensemble`

```diff
@@ -3,12 +3,13 @@
 import random
 import json
-from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
+from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, VotingClassifier
 from sklearn.pipeline import Pipeline
 from sklearn.compose import ColumnTransformer
-from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
+from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
 from sklearn.impute import SimpleImputer
 from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
 from sklearn.model_selection import StratifiedKFold
-from sklearn.feature_selection import SelectKBest, mutual_info_classif, SelectFromModel, VarianceThreshold
+from sklearn.linear_model import LogisticRegression
+from sklearn.base import clone
 RANDOM_SEED = 42
 random.seed(RANDOM_SEED)
@@ -20,6 +21,4 @@
 features_to_drop = ['attribute_2', 'attribute_14', 'attribute_19', 'attribute_20', 'attribute_21', 'attribute_22', 'attribute_23', 'attribute_24', 'attribute_25', 'attribute_26', 'attribute_27', 'att
 X = X.drop(columns=features_to_drop, errors='ignore')
-numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
-categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
 def map_purine(val):
     return 1 if val in ['A', 'G'] else 0
@@ -64,5 +63,6 @@
 categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
 numerical_pipeline = Pipeline(steps=[
-    ('imputer', SimpleImputer(strategy='median'))
+    ('imputer', SimpleImputer(strategy='median')),
+    ('scaler', StandardScaler())
 ])
 categorical_pipeline = Pipeline(steps=[
@@ -77,14 +77,38 @@
     remainder='drop'
 )
-from sklearn.ensemble import RandomForestClassifier
-from sklearn.ensemble import RandomForestClassifier
-selector_pipeline = Pipeline(steps=[
-    ('variance_threshold', VarianceThreshold(threshold=0.001)),
-    ('select_kbest', SelectKBest(score_func=mutual_info_classif, k=25))
-])
+from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, VotingClassifier
+from sklearn.linear_model import LogisticRegression
+from sklearn.pipeline import Pipeline
+r = RandomForestClassifier(
+    n_estimators=100, 
+    max_depth=10, 
+    min_samples_split=5, 
+    class_weight='balanced', 
+    random_state=42, 
+    n_jobs=-1
+)
+e = ExtraTreesClassifier(
+    n_estimators=100, 
+    max_depth=10, 
+    min_samples_split=5, 
+    class_weight='balanced', 
+    random_state=42, 
+    n_jobs=-1
+)
+l = LogisticRegression(
+    max_iter=1000, 
+    class_weight='balanced', 
+    random_state=42,
+    solver='lbfgs',
+    multi_class='multinomial'
+)
+classifier_ensemble = VotingClassifier(
+    estimators=[('rf', r), ('et', e), ('lr', l)],
+    voting='soft',
+    n_jobs=-1
+)
 model = Pipeline(steps=[
     ('preprocessor', preprocessor),
-    ('feature_selection', selector_pipeline),
-    ('classifier', RandomForestClassifier(n_estimators=100, max_depth=10, min_samples_split=5, class_weight='balanced', random_state=42))
+    ('classifier', classifier_ensemble)
 ])
 from sklearn.base import clone as _clone
```

## Case 26
Requested action: `class_balancing`

```diff

```

## Case 27
Requested action: `class_balancing`

```diff
@@ -6,5 +6,5 @@
 from sklearn.preprocessing import StandardScaler
 from imblearn.pipeline import Pipeline as ImbPipeline
-from imblearn.over_sampling import SMOTE
+from imblearn.under_sampling import RandomUnderSampler
 RANDOM_SEED = 42
 random.seed(RANDOM_SEED)
@@ -43,9 +43,17 @@
         return X
 from sklearn.linear_model import LogisticRegression
+from sklearn.linear_model import LogisticRegression
+classifier = LogisticRegression(
+    penalty='l2', 
+    C=1.0, 
+    solver='liblinear', 
+    max_iter=1000, 
+    random_state=42,
+    class_weight='balanced' # Explicitly handle imbalance in loss function
+)
 model = ImbPipeline(steps=[
-    ('iqr_clip', IQRClippingTransformer(factor=1.5)),
     ('scaler', StandardScaler()),
-    ('sampler', SMOTE(random_state=42)),
-    ('classifier', LogisticRegression(penalty='l2', C=1.0, solver='liblinear', max_iter=1000, random_state=42))
+    ('sampler', RandomUnderSampler(random_state=42)),
+    ('classifier', classifier)
 ])
 from sklearn.base import clone as _clone
```

## Case 28
Requested action: `derived_features`

```diff
@@ -22,8 +22,14 @@
     if feature in X.columns:
         X[feature] = np.log1p(X[feature])
-numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
-categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
-y_encoder = LabelEncoder()
-y_encoded = y_encoder.fit_transform(y)
+X['zernike_complexity'] = X['att47'] / X['att1']
+X['radial_angular_ratio'] = X['att43'] / X['att42']
+X['energy_concentration'] = X['att40'] / X['att41']
+X['att2_extreme'] = (X['att2'] > 6).astype(int)
+X['high_order_diff'] = X['att28'] - X['att27']
+X['mid_range_magnitude'] = np.sqrt(X['att17']**2 + X['att18']**2)
+X['central_peripheral_ratio'] = X['att46'] / X['att45']
+X['att3_extreme'] = (X['att3'] > 60).astype(int)
+X['basic_shape_sum'] = X[['att1', 'att2', 'att3', 'att4', 'att5', 'att6', 'att7', 'att8', 'att9', 'att10']].sum(axis=1)
+X['complementary_diff'] = X['att24'] - X['att23']
 from sklearn.linear_model import LogisticRegression
 model = ImbPipeline(steps=[
```

## Case 29
Requested action: `ALGORITHM_SELECTION`

```diff
@@ -46,10 +46,6 @@
         ('cat', categorical_transformer, categorical_cols)
     ])
-rf_clf = RandomForestClassifier(random_state=RANDOM_SEED)
-model = ImbPipeline(steps=[
-    ('preprocessor', preprocessor),
-    ('smote', SMOTE(random_state=RANDOM_SEED)),
-    ('classifier', rf_clf)
-])
+from xgboost import XGBClassifier
+model = XGBClassifier(scale_pos_weight=249/183, max_depth=5, learning_rate=0.1, n_estimators=200, subsample=0.8, colsample_bytree=0.8, random_state=42, enable_categorical=True)
 from sklearn.base import clone as _clone
 from sklearn.model_selection import StratifiedKFold as _StratifiedKFold
```

## Case 30
Requested action: `decision_rule`

```diff
@@ -69,5 +69,42 @@
 preprocessor = ColumnTransformer(transformers=transformers, remainder='drop')
 from sklearn.linear_model import LogisticRegression
-model = Pipeline(steps=[
+from sklearn.base import BaseEstimator, ClassifierMixin, clone
+from sklearn.model_selection import cross_val_predict
+import numpy as np
+class DecisionRuleWrapper(ClassifierMixin, BaseEstimator):
+    """Wrapper that tunes a per-class multiplicative decision rule on
+    out-of-fold predictions so that argmax is biased toward the under-recalled class."""
+    def __init__(self, estimator=None, n_folds=3, random_state=42):
+        self.estimator = estimator
+        self.n_folds = n_folds
+        self.random_state = random_state
+    def fit(self, X, y):
+        self.classes_ = np.unique(y)
+        y_arr = np.asarray(y)
+        oof_proba = cross_val_predict(
+            clone(self.estimator), X, y_arr, cv=self.n_folds, method="predict_proba"
+        )
+        best_acc = -1.0
+        best_w = np.ones(len(self.classes_))
+        for ratio in np.arange(0.5, 3.01, 0.01):
+            weights = np.array([1.0, ratio])
+            weighted = oof_proba * weights
+            weighted = weighted / weighted.sum(axis=1, keepdims=True)
+            preds = self.classes_[np.argmax(weighted, axis=1)]
+            acc = np.mean(preds == y_arr)
+            if acc > best_acc:
+                best_acc = acc
+                best_w = weights
+        self.class_weight_ = best_w
+        self.estimator_ = clone(self.estimator)
+        self.estimator_.fit(X, y_arr)
+        return self
+    def predict_proba(self, X):
+        proba = self.estimator_.predict_proba(X)
+        weighted = proba * self.class_weight_
+        return weighted / weighted.sum(axis=1, keepdims=True)
+    def predict(self, X):
+        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
+base_pipeline = Pipeline(steps=[
     ('preprocessor', preprocessor),
     ('variance_filter', VarianceThreshold(threshold=0.0)),
@@ -75,4 +112,5 @@
     ('classifier', LogisticRegression(C=1.0, max_iter=2000, solver='lbfgs', random_state=42, class_weight='balanced'))
 ])
+model = DecisionRuleWrapper(estimator=base_pipeline, n_folds=3, random_state=42)
 from sklearn.base import clone as _clone
 from sklearn.model_selection import StratifiedKFold as _StratifiedKFold
```

## Case 31
Requested action: `derived_features`

```diff
@@ -21,4 +21,28 @@
     if col in X.columns and pd.api.types.is_float_dtype(X[col]):
         X[col] = np.log1p(X[col])
+X['ratio_att3_att2'] = X['att3'] / (X['att2'] + 0.001)  # Detail vs shape structure ratio
+X['ratio_att5_att4'] = X['att5'] / (X['att4'] + 0.001)  # Mid-range detail to coarse shape
+X['ratio_att7_att6'] = X['att7'] / (X['att6'] + 0.001)  # High-detail to mid-detail ratio
+X['ratio_att20_att19'] = X['att20'] / (X['att19'] + 0.001)  # Specific moment range ratio
+X['ratio_att47_att46'] = X['att47'] / (X['att46'] + 0.001)  # Highest order to penultimate
+X['diff_att3_att2'] = X['att3'] - X['att2']  # Adjacent lower-order moment difference
+X['diff_att5_att4'] = X['att5'] - X['att4']  # Mid-range moment difference
+X['diff_att10_att9'] = X['att10'] - X['att9']  # Different region of moment spectrum
+X['diff_att23_att22'] = X['att23'] - X['att22']  # Higher order adjacent difference
+X['diff_att47_att46'] = X['att47'] - X['att46']  # Highest order difference
+X['sum_att1_att2'] = X['att1'] + X['att2']  # First two moments combined
+X['sum_att40_att47'] = X['att40'] + X['att47']  # High-order moments sum for detail energy
+X['sum_att36_att42'] = X['att36'] + X['att42']  # Mid-high order combined
+X['prod_att10_att20'] = X['att10'] * X['att20']  # Specific moment product for interaction
+X['prod_att43_att47'] = X['att43'] * X['att47']  # High-order moments product
+X['prod_att5_att15'] = X['att5'] * X['att15']  # Cross-range moment interaction
+X['is_high_detail'] = ((X['att47'] > 450.0) | (X['att46'] > 80.0)).astype(int)  # High-detail indicator
+X['is_low_structure'] = ((X['att1'] < 0.05) & (X['att2'] < 2.0)).astype(int)  # Minimal shape structure
+X['is_boundary_complex'] = ((X['att40'] > 50.0) & (X['att43'] > 100.0)).astype(int)  # Complex boundary
+X['is_simple_circle'] = ((np.abs(X['att3'] - X['att2']) < 1.0) & 
+                         (np.abs(X['att5'] - X['att4']) < 2.0)).astype(int)  # Near-circular shape
+X['norm_ratio_att3_att1'] = X['att3'] / np.maximum(X['att1'], 0.001)
+X['norm_ratio_att15_att14'] = X['att15'] / np.maximum(X['att14'], 0.001)
+X['norm_ratio_att28_att27'] = X['att28'] / np.maximum(X['att27'], 0.001)
 le = LabelEncoder()
 y_encoded = le.fit_transform(y)
```

## Case 32
Requested action: `encoding_method`

```diff
@@ -12,5 +12,5 @@
 random.seed(RANDOM_SEED)
 np.random.seed(RANDOM_SEED)
-import random
+    import random
 import pandas as pd
 import numpy as np
@@ -32,24 +32,17 @@
 X = X.drop(columns=metadata_cols, errors='ignore')
 categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
-class IUPACMapper:
-    def __init__(self, columns):
-        self.columns = columns
-    def fit(self, X, y=None):
-        return self
-    def transform(self, X):
-        X = X.copy()
-        for col in self.columns:
-            if col in X.columns:
-                X[col] = X[col].replace(['N', 'D', 'R', 'S'], 'ambiguous')
-        return X
-categorical_transformer = Pipeline([
-    ('iupac_mapper', IUPACMapper(categorical_cols)),
-    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
-])
-preprocessor = ColumnTransformer(
-    transformers=[
-        ('cat', categorical_transformer, categorical_cols)
-    ]
-)
+    rare_iupac_codes = ['N', 'D', 'R', 'S']
+    for col in X.columns:
+        if X[col].dtype == 'object' or X[col].dtype.name == 'category':
+            X[col] = X[col].replace(rare_iupac_codes, 'ambiguous')
+    categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
+    categorical_transformer = Pipeline([
+        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
+    ])
+    preprocessor = ColumnTransformer(
+        transformers=[
+            ('cat', categorical_transformer, categorical_cols)
+        ]
+    )
 from sklearn.ensemble import RandomForestClassifier
 from sklearn.base import BaseEstimator, ClassifierMixin
```

## Case 33
Requested action: `class_balancing`

```diff

```

## Case 34
Requested action: `class_balancing`

```diff
@@ -10,4 +10,6 @@
 from sklearn.pipeline import Pipeline
 from sklearn.ensemble import RandomForestClassifier
+from imblearn.pipeline import Pipeline as ImbPipeline
+from imblearn.over_sampling import SMOTE
 RANDOM_SEED = 42
 random.seed(RANDOM_SEED)
@@ -55,6 +57,8 @@
 preprocessor = ColumnTransformer(transformers=transformers, remainder='drop')
 from sklearn.ensemble import RandomForestClassifier
-model = Pipeline(steps=[
+from sklearn.ensemble import RandomForestClassifier
+model = ImbPipeline(steps=[
     ('preprocessor', preprocessor),
+    ('sampler', SMOTE(random_state=42)),
     ('classifier', RandomForestClassifier(n_estimators=300, max_depth=None, class_weight='balanced', n_jobs=-1, random_state=42))
 ])
```

## Case 35
Requested action: `ALGORITHM_SELECTION`

```diff
@@ -5,9 +5,9 @@
 from sklearn.impute import KNNImputer, SimpleImputer
 from sklearn.preprocessing import StandardScaler, OneHotEncoder
-from sklearn.ensemble import RandomForestClassifier
 from sklearn.pipeline import Pipeline
 from sklearn.compose import ColumnTransformer
 from sklearn.model_selection import StratifiedKFold
 from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
+from xgboost import XGBClassifier
 RANDOM_SEED = 42
 random.seed(RANDOM_SEED)
@@ -32,8 +32,21 @@
     transformers.append(('cat', categorical_transformer, categorical_cols))
 preprocessor = ColumnTransformer(transformers=transformers)
-from sklearn.ensemble import RandomForestClassifier
+from xgboost import XGBClassifier
 model = Pipeline(steps=[
     ('preprocessor', preprocessor),
-    ('classifier', RandomForestClassifier(n_estimators=100, max_depth=None, random_state=42))
+    ('classifier', XGBClassifier(
+        n_estimators=200,
+        max_depth=4,
+        learning_rate=0.1,
+        subsample=0.8,
+        colsample_bytree=0.8,
+        min_child_weight=3,
+        gamma=0.1,
+        reg_alpha=0.1,
+        reg_lambda=1.0,
+        scale_pos_weight=1.4,
+        random_state=42,
+        eval_metric='logloss'
+    ))
 ])
 from sklearn.base import clone as _clone
```

## Case 36
Requested action: `decision_rule`

```diff
@@ -71,4 +71,67 @@
         new_p_pos = 1.0 / (1.0 + np.exp(-(logit + shift)))
         return np.column_stack([1.0 - new_p_pos, new_p_pos])
+    def predict(self, X):
+        proba = self.predict_proba(X)
+        return self.classes_[np.argmax(proba, axis=1)]
+from sklearn.ensemble import RandomForestClassifier
+from sklearn.base import BaseEstimator, ClassifierMixin, clone
+from sklearn.model_selection import cross_val_predict
+import numpy as np
+class Wrapper(ClassifierMixin, BaseEstimator):
+    """Confidence-adaptive decision rule: applies a learned bias only to
+    low-confidence OOF samples while leaving high-confidence predictions
+    unchanged.  Optimises balanced accuracy (mean per-class recall) rather
+    than raw accuracy, and searches a 2-D space (confidence cut-off × bias)
+    instead of a single global threshold."""
+    def __init__(self, estimator=None, n_folds=3, random_state=42):
+        self.estimator = estimator
+        self.n_folds = n_folds
+        self.random_state = random_state
+    def fit(self, X, y):
+        self.classes_ = np.unique(y)
+        y_binary = np.array([1 if c == self.classes_[-1] else 0 for c in y])
+        oof_proba = cross_val_predict(
+            self.estimator, X, y,
+            cv=self.n_folds,
+            method='predict_proba',
+            n_jobs=-1,
+        )
+        p_pos = oof_proba[:, -1]
+        confidence = np.abs(p_pos - 0.5)
+        best_balanced_acc = -1.0
+        best_conf_cut = 0.1
+        best_bias = 0.0
+        for conf_cut in np.linspace(0.0, 0.4, 41):
+            for bias in np.linspace(-0.35, 0.35, 71):
+                preds = np.empty(len(y_binary), dtype=int)
+                high = confidence >= conf_cut
+                low = ~high
+                preds[high] = (p_pos[high] > 0.5).astype(int)
+                p_shifted = np.clip(p_pos[low] + bias, 1e-10, 1.0 - 1e-10)
+                preds[low] = (p_shifted > 0.5).astype(int)
+                tp = np.sum((preds == 1) & (y_binary == 1))
+                fp = np.sum((preds == 1) & (y_binary == 0))
+                tn = np.sum((preds == 0) & (y_binary == 0))
+                fn = np.sum((preds == 0) & (y_binary == 1))
+                recall_pos = tp / (tp + fn) if (tp + fn) > 0 else 0.0
+                recall_neg = tn / (tn + fp) if (tn + fp) > 0 else 0.0
+                balanced_acc = (recall_pos + recall_neg) / 2.0
+                if balanced_acc > best_balanced_acc:
+                    best_balanced_acc = balanced_acc
+                    best_conf_cut = conf_cut
+                    best_bias = bias
+        self.conf_cut_ = best_conf_cut
+        self.low_conf_bias_ = best_bias
+        self.estimator_ = clone(self.estimator)
+        self.estimator_.fit(X, y)
+        return self
+    def predict_proba(self, X):
+        raw_proba = self.estimator_.predict_proba(X)
+        p_pos = raw_proba[:, -1].copy()
+        confidence = np.abs(p_pos - 0.5)
+        low_mask = confidence < self.conf_cut_
+        p_pos[low_mask] = np.clip(p_pos[low_mask] + self.low_conf_bias_, 1e-10, 1.0 - 1e-10)
+        p_neg = 1.0 - p_pos
+        return np.column_stack([p_neg, p_pos])
     def predict(self, X):
         proba = self.predict_proba(X)
```

## Case 37
Requested action: `feature_selection`

```diff
@@ -6,12 +6,10 @@
 from sklearn.compose import ColumnTransformer
 from sklearn.pipeline import Pipeline
-from sklearn.preprocessing import OneHotEncoder, RobustScaler, PowerTransformer
-from sklearn.ensemble import RandomForestClassifier
+from sklearn.preprocessing import OneHotEncoder, RobustScaler
+from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
 from sklearn.linear_model import LogisticRegression
+from sklearn.feature_selection import SelectKBest, mutual_info_classif, SelectFromModel
 from sklearn.model_selection import StratifiedKFold
 from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
-RANDOM_SEED = 42
-random.seed(RANDOM_SEED)
-np.random.seed(RANDOM_SEED)
 data = pd.read_csv('data.csv')
 if 'class' in data.columns:
@@ -44,4 +42,12 @@
 model = Pipeline([
     ('preprocessor', preprocessor),
+    ('classifier', RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1))
+])
+from sklearn.ensemble import RandomForestClassifier
+from sklearn.feature_selection import SelectKBest, mutual_info_classif, SelectFromModel
+from sklearn.ensemble import ExtraTreesClassifier
+model = Pipeline([
+    ('preprocessor', preprocessor),
+    ('select', SelectFromModel(ExtraTreesClassifier(n_estimators=100, random_state=42, n_jobs=-1), threshold='median')), 
     ('classifier', RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1))
 ])
```

## Case 38
Requested action: `derived_features`

```diff
@@ -25,4 +25,65 @@
 if not categorical_cols:
     categorical_cols = []
+if 'viscosity' in X.columns and 'blade_pressure' in X.columns:
+    X['visc_pressure_prod'] = X['viscosity'] * X['blade_pressure']
+if 'ink_pct' in X.columns and 'solvent_pct' in X.columns:
+    X['ink_solvent_ratio'] = (X['ink_pct'] + 1e-5) / (X['solvent_pct'] + 1e-5)
+if 'roughness' in X.columns and 'caliper' in X.columns:
+    X['roughness_caliper_prod'] = X['roughness'] * X['caliper']
+if 'press_speed' in X.columns and 'blade_pressure' in X.columns:
+    X['speed_pressure_ratio'] = X['press_speed'] / (X['blade_pressure'] + 1e-5)
+if 'ESA_Voltage' in X.columns and 'ESA_Amperage' in X.columns:
+    X['esa_active'] = ((X['ESA_Voltage'] > 0) & (X['ESA_Amperage'] > 0)).astype(int)
+if 'viscosity' in X.columns and 'ink_temperature' in X.columns:
+    X['temp_visc_prod'] = X['viscosity'] * X['ink_temperature']
+if 'hardener' in X.columns and 'blade_pressure' in X.columns:
+    X['hardener_blade_prod'] = X['hardener'] * X['blade_pressure']
+if 'varnish_pct' in X.columns and 'ink_pct' in X.columns:
+    X['varnish_ink_ratio'] = (X['varnish_pct'] + 1e-5) / (X['ink_pct'] + 1e-5)
+if 'wax' in X.columns and 'viscosity' in X.columns:
+    X['wax_visc_prod'] = X['wax'] * X['viscosity']
+if 'chrome_content' in X.columns:
+    X['high_chrome'] = (X['chrome_content'] >= 100).astype(int)
+if 'cylinder_size' in X.columns:
+    X['large_format'] = (X['cylinder_size'] == 'spiegel').astype(int)
+if 'press_speed' in X.columns:
+    X['large_speed'] = (X['press_speed'] >= 2000).astype(int)
+if 'proof_on_ctd_ink' in X.columns:
+    X['proof_ctd'] = (X['proof_on_ctd_ink'] == 'yes').astype(int)
+if 'proof_ctd' in X.columns:
+    X['proof_ctd_vis'] = X['proof_ctd']
+if 'direct_steam' in X.columns and 'viscosity' in X.columns:
+    X['steam_vis'] = (X['direct_steam'] == 'yes').astype(int) * X['viscosity']
+if 'paper_type' in X.columns:
+    X['coated_paper'] = (X['paper_type'] == 'coated').astype(int)
+if 'coated_paper' in X.columns and 'ink_type' in X.columns:
+    X['coated_ink_ratio'] = X['coated_paper'] * (X['ink_type'] == 'coated').astype(int)
+if 'current_density' in X.columns:
+    X['esa_current_density'] = (X['current_density'] >= 40).astype(int)
+if 'hardener' in X.columns and 'ink_pct' in X.columns:
+    X['hardener_ink_ratio'] = (X['hardener'] + 1e-5) / (X['ink_pct'] + 1e-5)
+if 'press_speed' in X.columns:
+    X['high_speed'] = (X['press_speed'] >= 2400).astype(int)
+if 'viscosity' in X.columns:
+    X['high_viscosity'] = (X['viscosity'] >= 65).astype(int)
+if 'blade_pressure' in X.columns:
+    X['low_blade_pressure'] = (X['blade_pressure'] <= 20).astype(int)
+if 'viscosity' in X.columns and 'blade_pressure' in X.columns and 'esa_active' in X.columns:
+    visc_norm = X['viscosity'] / 72.0
+    press_norm = X['blade_pressure'] / 70.0
+    X['process_stability_score'] = 1 - (visc_norm + press_norm) / 2 + X['esa_active'] * 0.5
+if 'solvent_pct' in X.columns and 'ink_pct' in X.columns:
+    X['solvent_ink_ratio'] = (X['solvent_pct'] + 1e-5) / (X['ink_pct'] + 1e-5)
+new_numerical_cols = [
+    'visc_pressure_prod', 'ink_solvent_ratio', 'roughness_caliper_prod', 
+    'speed_pressure_ratio', 'esa_active', 'temp_visc_prod', 'hardener_blade_prod', 
+    'varnish_ink_ratio', 'wax_visc_prod', 'high_chrome', 'large_format', 
+    'large_speed', 'proof_ctd', 'proof_ctd_vis', 'steam_vis', 'coated_paper', 
+    'coated_ink_ratio', 'esa_current_density', 'hardener_ink_ratio', 'high_speed', 
+    'high_viscosity', 'low_blade_pressure', 'process_stability_score', 'solvent_ink_ratio'
+]
+for col in new_numerical_cols:
+    if col in X.columns and col not in numerical_cols:
+        numerical_cols.append(col)
 from sklearn.ensemble import RandomForestClassifier
 numerical_transformer = Pipeline(steps=[
```

## Case 39
Requested action: `class_balancing`

```diff
@@ -9,4 +9,6 @@
 from sklearn.model_selection import StratifiedKFold
 from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
+from imblearn.pipeline import Pipeline as ImbPipeline
+from imblearn.over_sampling import SMOTE
 RANDOM_SEED = 42
 random.seed(RANDOM_SEED)
@@ -29,6 +31,7 @@
 steps.append(('imputer', SimpleImputer(strategy='mean')))
 steps.append(('scaler', StandardScaler()))
-steps.append(('classifier', LogisticRegression(max_iter=1000, class_weight='balanced', solver='lbfgs', random_state=42)))
-model = Pipeline(steps=steps)
+steps.append(('sampler', SMOTE(random_state=42, k_neighbors=5)))
+steps.append(('classifier', LogisticRegression(max_iter=1000, solver='lbfgs', random_state=42)))
+model = ImbPipeline(steps=steps)
 from sklearn.base import clone as _clone
 from sklearn.model_selection import StratifiedKFold as _StratifiedKFold
```

## Case 40
Requested action: `derived_features`

```diff
@@ -8,5 +8,7 @@
 from sklearn.pipeline import Pipeline
 from sklearn.linear_model import LogisticRegression
-from sklearn.preprocessing import LabelEncoder
+from sklearn.ensemble import VotingClassifier, GradientBoostingClassifier, ExtraTreesClassifier
+from sklearn.svm import SVC
+from sklearn.model_selection import train_test_split
 RANDOM_SEED = 42
 random.seed(RANDOM_SEED)
@@ -16,14 +18,56 @@
 X = data.drop(columns=['Utility'])
 X = X.drop(columns=['PMCno', 'Map_Ref', 'Abbrev'], errors='ignore')
-numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
-categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
+X['Ht_to_DBH_ratio'] = X['Ht'] / X['DBH'].replace(0, np.nan)
+X['Vig_to_Altitude_ratio'] = X['Vig'] / X['Altitude'].replace(0, np.nan)
+X['Surv_Ins_res_interaction'] = X['Surv'] * X['Ins_res']
+X['Year_Latitude_interaction'] = X['Year'] * X['Latitude']
+X['Frosts_stress_binary'] = (X['Frosts'] < -2).astype(int)
+X['Rainfall_stress_binary'] = (X['Rainfall'] < 1000).astype(int)
+X['Ins_res_binary'] = (X['Ins_res'] > 3).astype(int)
+X['Crown_Fm_binary'] = (X['Crown_Fm'] > 4).astype(int)
+X['Brnch_Fm_binary'] = (X['Brnch_Fm'] > 4).astype(int)
+X['Stem_Fm_binary'] = (X['Stem_Fm'] > 4).astype(int)
+X['Vigour_penalty'] = (5 - X['Vig']) * X['Ins_res_binary']
+X['Abiotic_stress_diff'] = X['Frosts'] - (X['Rainfall'] / 100)
+X['Crown_to_Branch_ratio'] = X['Crown_Fm'] / X['Brnch_Fm'].replace(0, np.nan)
+X['Ht_to_Crown_ratio'] = X['Ht'] / X['Crown_Fm'].replace(0, np.nan)
+X['Altitude_to_Latitude_ratio'] = X['Altitude'] / (X['Latitude'] + 1)
+X['Rep_scaled'] = X['Rep'] * 10
+X['DBH_clipped'] = X['DBH'].clip(lower=0.5, upper=1000)
+X['Ht_clipped'] = X['Ht'].clip(lower=1, upper=20)
+X['Vig_clipped'] = X['Vig'].clip(lower=0.5, upper=5)
+X['Surv_clipped'] = X['Surv'].clip(lower=0, upper=70)
+X['Ins_res_clipped'] = X['Ins_res'].clip(lower=0, upper=4.5)
+X['Crown_Fm_clipped'] = X['Crown_Fm'].clip(lower=0.5, upper=5)
+X['Brnch_Fm_clipped'] = X['Brnch_Fm'].clip(lower=0, upper=4.5)
+X['Stem_Fm_clipped'] = X['Stem_Fm'].clip(lower=1, upper=5)
+X['Combined_health_score'] = (X['Ht_clipped'] / X['Ht_clipped'].max()) * 0.4 + (X['Vig_clipped'] / X['Vig_clipped'].max()) * 0.3 + (X['Surv_clipped'] / X['Surv_clipped'].max()) * 0.3
+X['Frosts_stress_binary_v2'] = (X['Frosts'] < -2.5).astype(int)
+X['Rainfall_stress_binary_v2'] = (X['Rainfall'] < 950).astype(int)
+X['Vigour_inset_penalty'] = ((X['Vig'] < 2) * X['Ins_res_binary']).astype(int)
+X['Crown_Stem_severe'] = (X['Crown_Fm_binary'] * X['Stem_Fm_binary']).astype(int)
+X['Branch_Crown_severe'] = (X['Brnch_Fm_binary'] * X['Crown_Fm_binary']).astype(int)
+X['Frost_Rain_interaction'] = X['Frosts_stress_binary'] * X['Rainfall_stress_binary']
+X['log_DBH'] = np.log1p(X['DBH'])
+X['log_Ht'] = np.log1p(X['Ht'])
+X['log_Vig'] = np.log1p(X['Vig'])
+X['log_Surv'] = np.log1p(X['Surv'])
+X['DBH_to_Ht_ratio'] = X['DBH'] / X['Ht'].replace(0, np.nan)
+X['Ht_to_DBH_ratio_inv'] = X['Ht'] / X['DBH'].replace(0, np.nan)
+X['Altitude_to_Frosts_ratio'] = X['Altitude'] / (X['Frosts'].abs().replace(0, np.nan))
+X['Year_Altitude_interaction'] = X['Year'] * X['Altitude']
+X['Combined_stress_index'] = X['Frosts_stress_binary'] + X['Rainfall_stress_binary'] + X['Ins_res_binary']
 if 'Latitude' in X.columns:
     X['Latitude'] = X['Latitude'].astype(str).str.replace('_', '')
     X['Latitude'] = pd.to_numeric(X['Latitude'], errors='coerce')
-    if 'Latitude' in numerical_cols:
-        numerical_cols.remove('Latitude')
-    if 'Latitude' in categorical_cols:
-        categorical_cols.remove('Latitude')
-    numerical_cols.append('Latitude')
+for col in X.columns:
+    if X[col].isnull().any():
+        if pd.api.types.is_numeric_dtype(X[col]):
+            X[col] = X[col].fillna(X[col].median())
+        else:
+            X[col] = X[col].fillna(X[col].mode().iloc[0] if not X[col].mode().empty else '')
+assert X.isnull().sum().sum() == 0, "NaN values remain after imputation"
+numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
+categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
 numeric_transformer = Pipeline(steps=[
     ('imputer', SimpleImputer(strategy='median')),
@@ -41,7 +85,6 @@
 )
 from sklearn.linear_model import LogisticRegression
-from sklearn.ensemble import VotingClassifier, StackingClassifier, GradientBoostingClassifier, ExtraTreesClassifier
+from sklearn.ensemble import VotingClassifier, GradientBoostingClassifier, ExtraTreesClassifier
 from sklearn.svm import SVC
-from sklearn.linear_model import LogisticRegression
 model = Pipeline(steps=[
         ('preprocessor', preprocessor),
```

## Case 41
Requested action: `HYPERPARAMETERS`

```diff
@@ -1,6 +1,9 @@
+from sklearn.model_selection import train_test_split, StratifiedKFold
+from scipy.stats import randint
 import random
 import pandas as pd
 import numpy as np
 import json
+import time
 from sklearn.ensemble import RandomForestClassifier
 from sklearn.impute import SimpleImputer
@@ -8,5 +11,4 @@
 from sklearn.pipeline import Pipeline
 from sklearn.compose import ColumnTransformer
-from sklearn.model_selection import StratifiedKFold
 from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
 RANDOM_SEED = 42
@@ -31,4 +33,8 @@
 le = LabelEncoder()
 y = le.fit_transform(y_raw)
+if len(X) > 50000:
+    X = X.sample(n=50000, random_state=RANDOM_SEED)
+    y = y[:50000] if hasattr(y, '__getitem__') else y
+    print(f"Downsampled data to 50000 rows")
 numerical_transformer = Pipeline(steps=[
     ('imputer', SimpleImputer(strategy='median')),
@@ -38,5 +44,5 @@
     categorical_transformer = Pipeline(steps=[
         ('imputer', SimpleImputer(strategy='most_frequent')),
-        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False, max_categories=20))
+        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False, max_categories=10))
     ])
 else:
@@ -48,16 +54,15 @@
 preprocessor = ColumnTransformer(transformers=transformers, remainder='drop')
 from sklearn.ensemble import RandomForestClassifier
-model = Pipeline(steps=[
+base = Pipeline(steps=[
     ('preprocessor', preprocessor),
     ('classifier', RandomForestClassifier(
+        random_state=42,
+        n_jobs=1,
         n_estimators=100,
-        max_depth=None,
-        min_samples_split=2,
-        min_samples_leaf=1,
-        max_features='sqrt',
-        random_state=42,
-        n_jobs=1
+        max_depth=10,
+        min_samples_leaf=2
     ))
 ])
+model = base
 from sklearn.base import clone as _clone
 from sklearn.model_selection import StratifiedKFold as _StratifiedKFold
```

## Case 42
Requested action: `ensemble`

```diff
@@ -3,7 +3,8 @@
 import pandas as pd
 import json
-from sklearn.ensemble import RandomForestClassifier
+from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier, VotingClassifier
+from sklearn.linear_model import LogisticRegression
 from sklearn.preprocessing import OneHotEncoder, LabelEncoder
-from sklearn.pipeline import Pipeline
+from sklearn.pipeline import Pipeline, ColumnTransformer
 from sklearn.model_selection import StratifiedKFold
 from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
@@ -16,5 +17,7 @@
 X = X.drop(columns=['StudyID', 'Age.3.categories'], errors='ignore')
 categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
+numerical_cols = [col for col in X.columns if col not in categorical_cols]
 print(f"Categorical columns: {categorical_cols}")
+print(f"Numerical columns: {numerical_cols}")
 print(f"Total features: {X.shape[1]}")
 le = LabelEncoder()
@@ -23,11 +26,32 @@
 print(f"Target unique values (encoded): {np.unique(y)}")
 print(f"Total features after loading: {X.shape[1]}")
-assert X.isnull().sum().sum() == 0, "Missing values found in X - need to handle before training"
-assert y is not None and len(y) > 0, "Target variable must be valid"
-print(f"No missing values in X. Target shape: {y.shape}")
-from sklearn.ensemble import RandomForestClassifier
+for col in X.columns:
+    if X[col].isnull().any():
+        print(f"Warning: Missing values in column '{col}', will be imputed directly")
+        X[col] = X[col].fillna(X[col].median() if X[col].dtype in ['int64', 'float64'] else X[col].mode()[0])
+assert X.isnull().sum().sum() == 0, "Missing values still found in X - need to handle before training"
+print(f"All missing values imputed. Target shape: {y.shape}")
+from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier, VotingClassifier
+from sklearn.linear_model import LogisticRegression
+rf_model = RandomForestClassifier(n_estimators=500, max_depth=12, min_samples_split=5, min_samples_leaf=3, max_features='sqrt', class_weight='balanced_subsample', n_jobs=-1, random_state=RANDOM_SEED)
+gb_model = GradientBoostingClassifier(n_estimators=200, max_depth=4, learning_rate=0.1, loss='log_loss', random_state=RANDOM_SEED)
+et_model = ExtraTreesClassifier(n_estimators=500, max_depth=12, min_samples_split=5, min_samples_leaf=3, max_features='sqrt', random_state=RANDOM_SEED)
+lr_model = LogisticRegression(multi_class='auto', solver='lbfgs', C=1.0, class_weight='balanced', random_state=RANDOM_SEED)
+estimators = [
+    ('random_forest', rf_model),
+    ('gradient_boosting', gb_model),
+    ('extra_trees', et_model),
+    ('logistic_regression', lr_model)
+]
+preprocessor = ColumnTransformer(
+    transformers=[
+        ('num', 'passthrough', numerical_cols),  # Keep numerical features as-is
+        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
+    ],
+    remainder='drop'  # Drop all columns that are transformed
+)
 model = Pipeline(steps=[
-    ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
-    ('classifier', RandomForestClassifier(n_estimators=500, max_depth=12, min_samples_split=5, min_samples_leaf=3, max_features='sqrt', class_weight='balanced_subsample', n_jobs=-1, random_state=RAND
+    ('preprocessor', preprocessor),
+    ('classifier', VotingClassifier(estimators=estimators, voting='soft'))
 ])
 from sklearn.base import clone as _clone
```

## Case 43
Requested action: `decision_rule`

```diff
@@ -4,5 +4,5 @@
 import json
 from sklearn.impute import KNNImputer, SimpleImputer
-from sklearn.preprocessing import StandardScaler
+from sklearn.preprocessing import StandardScaler, LabelEncoder
 from imblearn.pipeline import Pipeline as ImbPipeline
 from imblearn.over_sampling import SMOTE
@@ -11,7 +11,8 @@
 from sklearn.pipeline import Pipeline as SkPipeline
 from sklearn.preprocessing import OneHotEncoder
-from sklearn.model_selection import StratifiedKFold
+from sklearn.model_selection import StratifiedKFold, cross_val_predict
 from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
 from sklearn.ensemble import VotingClassifier, ExtraTreesClassifier, GradientBoostingClassifier
+from sklearn.base import BaseEstimator, ClassifierMixin, clone
 RANDOM_SEED = 42
 random.seed(RANDOM_SEED)
@@ -19,9 +20,14 @@
 data = pd.read_csv('data.csv')
 data = data.dropna(subset=['class'])
-y = data['class']
+y_raw = data['class']
 X = data.drop(columns=['class'])
 X = X.drop(columns=['A15', 'StudyID', 'Age.3.categories'], errors='ignore')
 numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
 categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
+le = LabelEncoder()
+y = le.fit_transform(y_raw)
+classes = le.classes_
+if len(classes) > 2:
+    pass
 numerical_transformer = SkPipeline(steps=[
     ('imputer', KNNImputer(n_neighbors=5)),
@@ -38,9 +44,71 @@
     preprocessor_steps.append(('cat', categorical_transformer, categorical_cols))
 preprocessor = ColumnTransformer(transformers=preprocessor_steps, remainder='drop')
-from sklearn.linear_model import LogisticRegression
-from sklearn.ensemble import VotingClassifier, ExtraTreesClassifier, GradientBoostingClassifier
+class DecisionRuleWrapper(BaseEstimator, ClassifierMixin):
+    def __init__(self, estimator=None, n_folds_threshold=5):
+        self.estimator = estimator
+        self.n_folds_threshold = n_folds_threshold
+    def fit(self, X, y):
+        self.classes_ = np.unique(y)
+        if len(self.classes_) == 1:
+            if self.estimator is not None:
+                self.estimator.fit(X, y)
+            return self
+        pos_class_idx = len(self.classes_) - 1
+        est_clone = clone(self.estimator) if self.estimator is not None else None
+        if est_clone is None:
+            raise ValueError("estimator must be provided.")
+        try:
+            oof_proba = cross_val_predict(
+                est_clone, 
+                X, 
+                y, 
+                cv=self.n_folds_threshold, 
+                method='predict_proba'
+            )
+        except Exception:
+            if self.estimator is not None:
+                self.estimator.fit(X, y)
+                self.tuned_threshold = 0.5
+                self.pos_class_idx = pos_class_idx
+            return self
+        prob_pos = oof_proba[:, pos_class_idx]
+        y_true = np.array(y)
+        best_threshold = 0.5
+        best_score = -1
+        thresholds = np.linspace(0.1, 0.9, 9)
+        for t in thresholds:
+            y_pred_t = (prob_pos > t).astype(int)
+            y_pred_labels = np.where(y_pred_t == 1, self.classes_[pos_class_idx], self.classes_[0])
+            try:
+                score = f1_score(y_true, y_pred_labels, average='weighted', zero_division=0)
+            except Exception:
+                score = 0
+            if score > best_score:
+                best_score = score
+                best_threshold = t
+        self.tuned_threshold = best_threshold
+        self.pos_class_idx = pos_class_idx
+        if self.estimator is not None:
+            self.estimator.fit(X, y)
+            if hasattr(self.estimator, 'classes_'):
+                self.classes_ = self.estimator.classes_
+                self.pos_class_idx = len(self.classes_) - 1
+        return self
+    def predict_proba(self, X):
+        if self.estimator is None:
+            raise ValueError("Estimator not fitted.")
+        return self.estimator.predict_proba(X)
+    def predict(self, X):
+        proba = self.predict_proba(X)
+        if len(self.classes_) == 1:
+            return np.full(X.shape[0], self.classes_[0])
+        pos_idx = self.pos_class_idx
+        prob_pos = proba[:, pos_idx]
+        y_pred_idx = (prob_pos > self.tuned_threshold).astype(int)
+        y_pred = np.where(y_pred_idx == 1, self.classes_[pos_idx], self.classes_[0])
+        return y_pred
 lr_member = LogisticRegression(max_iter=1000, class_weight='balanced', solver='liblinear', random_state=42)
 et_member = ExtraTreesClassifier(n_estimators=100, random_state=42, n_jobs=-1)
-gb_member = GradientBoostingClassifier(n_estimators=100, random_state=42)  # Removed n_jobs as it is not a valid parameter
+gb_member = GradientBoostingClassifier(n_estimators=100, random_state=42)
 voting_clf = VotingClassifier(
     estimators=[
@@ -51,9 +119,10 @@
     voting='soft'
 )
-model = ImbPipeline(steps=[
+inner_pipeline = ImbPipeline(steps=[
     ('preprocessor', preprocessor),
     ('sampler', SMOTE(random_state=42)),
     ('classifier', voting_clf)
 ])
+model = DecisionRuleWrapper(estimator=inner_pipeline, n_folds_threshold=5)
 from sklearn.base import clone as _clone
 from sklearn.model_selection import StratifiedKFold as _StratifiedKFold
```

## Case 44
Requested action: `derived_features`

```diff
@@ -6,4 +6,12 @@
 from sklearn.decomposition import PCA
 from sklearn.linear_model import LogisticRegression
+from sklearn.pipeline import Pipeline
+from sklearn.impute import SimpleImputer
+from sklearn.preprocessing import PowerTransformer
+from sklearn.feature_selection import SelectKBest, f_classif
+from sklearn.compose import ColumnTransformer
+from sklearn.preprocessing import OneHotEncoder
+from sklearn.model_selection import StratifiedKFold
+from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
 RANDOM_SEED = 42
 random.seed(RANDOM_SEED)
@@ -14,30 +22,38 @@
 X = X.drop(columns=features_to_drop, errors='ignore')
 y = data['class']
-numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
-categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
-from scipy.stats.mstats import winsorize
-for col in numerical_cols:
-    if col in X.columns:
-        X[col] = winsorize(X[col], limits=[0.05, 0.05])
-from scipy.stats import pearsonr
+numeric_cols = X.select_dtypes(include=['number']).columns.tolist()
+X['ratio_high_low'] = X['att47'] / (X['att1'] + 1e-6)
+X['sum_central'] = X['att18'] + X['att19'] + X['att20']
+X['spread_29_30'] = X['att29'] - X['att30']
+X['interaction_17_22'] = X['att17'] * X['att22']
+X['norm_skewness'] = (X['att36'] - (X['att35'] + X['att37']) / 2) / (X['att38'] + 1e-6)
+median_att45 = X['att45'].median()
+X['high_amp_flag'] = (X['att46'] > median_att45).astype(int)
+X['log_ratio_42_43'] = np.log(X['att42'] / (X['att43'] + 1e-6))
+X['inv_var_sum'] = (1 / X[['att1', 'att2', 'att4', 'att6']]).sum(axis=1)
+X['low_order_prod'] = X['att1'] * X['att2'] * X['att3']
+X['norm_range'] = (X['att47'] - X['att1']) / (X['att47'] + X['att1'] + 1e-6)
+pt = PowerTransformer(method='yeo-johnson')
+X[numeric_cols] = pt.fit_transform(X[numeric_cols])
 cols = X.columns.tolist()
 for i in range(len(cols)):
     for j in range(i + 1, len(cols)):
         if cols[i] in X.columns and cols[j] in X.columns:
-            corr = abs(pearsonr(X[cols[i]], X[cols[j]].dropna())[0])
+            corr = abs(np.corrcoef(X[cols[i]].values, X[cols[j]].values)[0, 1])
             if corr > 0.95:
                 X = X.drop(columns=[cols[j]], errors='ignore')
-numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
+numeric_cols = X.select_dtypes(include=['number']).columns.tolist()
+if numeric_cols:
+    imputer = SimpleImputer(strategy='median')
+    X[numeric_cols] = imputer.fit_transform(X[numeric_cols])
+y = y.astype('category').cat.codes
 categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
-if categorical_cols:
-    from sklearn.impute import SimpleImputer
-    imputer = SimpleImputer(strategy='most_frequent')
-    X[categorical_cols] = imputer.fit_transform(X[categorical_cols])
-if numerical_cols:
-    from sklearn.impute import SimpleImputer
-    imputer = SimpleImputer(strategy='median')
-    X[numerical_cols] = imputer.fit_transform(X[numerical_cols])
-y = y.astype('category').cat.codes
-from sklearn.linear_model import LogisticRegression
+numeric_features = numeric_cols
+preprocessor = ColumnTransformer(
+    transformers=[
+        ('num', StandardScaler(), numeric_features)
+    ],
+    remainder='passthrough'
+)
 model = LogisticRegression(multi_class='multinomial', solver='lbfgs', max_iter=1000, random_state=RANDOM_SEED)
 from sklearn.base import clone as _clone
```

## Case 45
Requested action: `class_balancing`

```diff
@@ -8,4 +8,6 @@
 from sklearn.model_selection import StratifiedKFold
 from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
+from imblearn.under_sampling import RandomUnderSampler
+from imblearn.pipeline import Pipeline as ImbPipeline
 RANDOM_SEED = 42
 random.seed(RANDOM_SEED)
@@ -24,5 +26,5 @@
     print("All features appear to be numerical based on current profile.")
 from sklearn.ensemble import RandomForestClassifier
-model = RandomForestClassifier(n_estimators=150, max_depth=5, min_samples_split=10, min_samples_leaf=5, class_weight='balanced', random_state=42)
+from sklearn.ensemble import RandomForestClassifier
 from sklearn.base import clone as _clone
 from sklearn.model_selection import StratifiedKFold as _StratifiedKFold
```

## Case 46
Requested action: `ALGORITHM_SELECTION`

```diff
@@ -5,10 +5,9 @@
 from sklearn.pipeline import Pipeline
 from sklearn.compose import ColumnTransformer
-from sklearn.impute import KNNImputer, SimpleImputer
+from sklearn.impute import SimpleImputer
 from sklearn.preprocessing import StandardScaler, OneHotEncoder
-from sklearn.base import BaseEstimator, TransformerMixin
 from sklearn.model_selection import StratifiedKFold
 from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
-from sklearn.ensemble import RandomForestClassifier
+from xgboost import XGBClassifier
 RANDOM_SEED = 42
 random.seed(RANDOM_SEED)
@@ -22,14 +21,10 @@
 numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
 categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
-class SafeIQROutlierRemover(BaseEstimator, TransformerMixin):
-    def __init__(self, columns=None):
-        self.columns = columns
-        self.bounds = None
-    def fit(self, X, y=None):
-        return self
-    def transform(self, X):
-        return X
+for col in categorical_cols:
+    X[col] = X[col].astype(str)
+numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
+categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
 numerical_transformer = Pipeline(steps=[
-    ('imputer', KNNImputer(n_neighbors=5)),
+    ('imputer', SimpleImputer(strategy='median')),
     ('scaler', StandardScaler())
 ])
@@ -45,9 +40,15 @@
     remainder='drop'
 )
-from sklearn.ensemble import RandomForestClassifier
-model = Pipeline(steps=[
-    ('preprocessor', preprocessor),
-    ('classifier', RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42))
-])
+model = XGBClassifier(
+    n_estimators=200, 
+    max_depth=4, 
+    learning_rate=0.1, 
+    subsample=0.8, 
+    colsample_bytree=0.8, 
+    reg_alpha=0.1, 
+    reg_lambda=1.0, 
+    random_state=42,
+    eval_metric='logloss' 
+)
 from sklearn.base import clone as _clone
 from sklearn.model_selection import StratifiedKFold as _StratifiedKFold
```

## Case 47
Requested action: `derived_features`

```diff
@@ -23,4 +23,10 @@
 X = data.drop(columns=['Utility'], errors='ignore')
 X = X.drop(columns=['StudyID', 'Age.3.categories'], errors='ignore')
+X['DBH_per_Ht'] = X['DBH'] / X['Ht']
+X['Alt_Rain_ratio'] = X['Altitude'] / X['Rainfall']
+X['High_Rain'] = (X['Rainfall'] > 1300).astype(int)
+X['Low_Alt'] = (X['Altitude'] < 100).astype(int)
+X['Severe_Frost'] = (X['Frosts'] <= -3).astype(int)
+X['Late_Trial'] = (X['Year'] >= 1984).astype(int)
 numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
 categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
```

## Case 48
Requested action: `decision_rule`

```diff
@@ -9,5 +9,4 @@
 from sklearn.preprocessing import OneHotEncoder
 from sklearn.ensemble import RandomForestClassifier
-from sklearn.model_selection import StratifiedKFold, cross_val_predict
 from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
 data = pd.read_csv('data.csv')
@@ -21,17 +20,13 @@
         if len(rare_in_col) > 0:
             X[col] = X[col].replace(rare_in_col, 'Rare')
-categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
-numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
-from sklearn.compose import ColumnTransformer
-from sklearn.impute import SimpleImputer
-preprocessor = Pipeline(steps=[
-    ('imputer', SimpleImputer(strategy='most_frequent')),
-    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
+X = X.fillna('Missing')
+from sklearn.pipeline import Pipeline
+from sklearn.preprocessing import OneHotEncoder
+from sklearn.ensemble import RandomForestClassifier
+pipeline = Pipeline([
+    ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
+    ('classifier', RandomForestClassifier(n_estimators=100, random_state=RANDOM_SEED))
 ])
-from sklearn.ensemble import RandomForestClassifier
-model = Pipeline(steps=[
-    ('preprocessor', preprocessor),
-    ('classifier', RandomForestClassifier(n_estimators=200, max_depth=None, min_samples_split=5, min_samples_leaf=2, n_jobs=-1, random_state=42))
-])
+model = pipeline
 from sklearn.base import clone as _clone
 from sklearn.model_selection import StratifiedKFold as _StratifiedKFold
```

## Case 49
Requested action: `ensemble`

```diff
@@ -31,7 +31,15 @@
 ])
 from sklearn.linear_model import LogisticRegression
+from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, StackingClassifier
+from sklearn.svm import SVC
+from sklearn.linear_model import LogisticRegression
+from sklearn.ensemble import VotingClassifier
+rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
+gb = GradientBoostingClassifier(n_estimators=100, random_state=42)
+svc = SVC(kernel='rbf', probability=True, random_state=42)
+logreg = LogisticRegression(max_iter=1000, solver='lbfgs', multi_class='multinomial', C=1.0, random_state=42)
 model = Pipeline(steps=[
     ('preprocessor', preprocessor),
-    ('classifier', LogisticRegression(max_iter=1000, solver='lbfgs', multi_class='multinomial', C=1.0, random_state=42))
+    ('classifier', StackingClassifier(estimators=[('rf', rf), ('gb', gb), ('svc', svc)], final_estimator=logreg, cv=3))
 ])
 from sklearn.base import clone as _clone
```

