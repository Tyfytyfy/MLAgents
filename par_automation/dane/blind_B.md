## Case 50
Requested action: `decision_rule`

```diff
@@ -19,4 +19,7 @@
 numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
 categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
+if not np.issubdtype(y.dtype, np.number):
+    le = LabelEncoder()
+    y = le.fit_transform(y)
 class CorrelationSelector(BaseEstimator, TransformerMixin):
     def __init__(self, threshold=0.9):
@@ -38,6 +41,5 @@
 X_processed = preprocessor.fit_transform(X)
 X_processed = pd.DataFrame(X_processed, columns=[f'feature_{i}' for i in range(X_processed.shape[1])])
-from sklearn.linear_model import LogisticRegression
-model = LogisticRegression(penalty='l2', C=1.0, max_iter=1000, random_state=42)
+model = LogisticRegression(max_iter=1000, random_state=RANDOM_SEED)
 from sklearn.base import clone as _clone
 from sklearn.model_selection import StratifiedKFold as _StratifiedKFold
```

## Case 51
Requested action: `class_balancing`

```diff
@@ -17,14 +17,13 @@
 import json
 from sklearn.ensemble import RandomForestClassifier
-from sklearn.preprocessing import RobustScaler
+from sklearn.preprocessing import RobustScaler, OneHotEncoder
 from sklearn.pipeline import Pipeline
 from sklearn.impute import SimpleImputer
 from sklearn.model_selection import StratifiedKFold
 from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
-from sklearn.preprocessing import RobustScaler, OneHotEncoder
+from imblearn.pipeline import Pipeline as ImbPipeline
+from imblearn.over_sampling import SMOTE
+from imblearn.under_sampling import RandomUnderSampler
 from sklearn.compose import ColumnTransformer
-RANDOM_SEED = 42
-random.seed(RANDOM_SEED)
-np.random.seed(RANDOM_SEED)
 data = pd.read_csv('data.csv')
 y = data['Class']
@@ -68,4 +67,32 @@
 ])
 from sklearn.ensemble import RandomForestClassifier
+n_estimators = 200
+max_depth = None
+min_samples_split = 2
+class_weight = 'balanced'
+random_state = 42
+n_jobs = -1
+preprocessor = ColumnTransformer(
+    transformers=[
+        ('num', Pipeline(steps=[
+            ('imputer', SimpleImputer(strategy='median')),
+            ('scaler', RobustScaler())
+        ]), numerical_cols),
+    ],
+    remainder='passthrough'
+)
+model = ImbPipeline(steps=[
+    ('preprocessor', preprocessor),
+    ('smote', SMOTE(random_state=random_state)),
+    ('undersample', RandomUnderSampler(random_state=random_state)),
+    ('classifier', RandomForestClassifier(
+        n_estimators=n_estimators,
+        max_depth=max_depth,
+        min_samples_split=min_samples_split,
+        class_weight=class_weight,
+        random_state=random_state,
+        n_jobs=n_jobs
+    ))
+])
 from sklearn.base import clone as _clone
 from sklearn.model_selection import StratifiedKFold as _StratifiedKFold
```

## Case 52
Requested action: `feature_selection`

```diff
@@ -7,4 +7,5 @@
 from sklearn.impute import SimpleImputer
 from sklearn.base import BaseEstimator, TransformerMixin
+from sklearn.feature_selection import SelectKBest, mutual_info_classif, VarianceThreshold
 from imblearn.pipeline import Pipeline as ImbPipeline
 from imblearn.over_sampling import SMOTE
```

## Case 53
Requested action: `scaling_method`

```diff
@@ -4,5 +4,5 @@
 import json
 from sklearn.impute import KNNImputer, SimpleImputer
-from sklearn.preprocessing import RobustScaler, OneHotEncoder, FunctionTransformer
+from sklearn.preprocessing import RobustScaler, OneHotEncoder, FunctionTransformer, StandardScaler
 from sklearn.linear_model import LogisticRegression
 from sklearn.pipeline import Pipeline
@@ -75,4 +75,6 @@
     transformers.append(('cat', cat_pipeline, categorical_cols))
 preprocessor = ColumnTransformer(transformers=transformers, remainder='drop')
+from sklearn.linear_model import LogisticRegression
+from sklearn.pipeline import Pipeline
 from sklearn.linear_model import LogisticRegression
 from sklearn.pipeline import Pipeline
```

## Case 54
Requested action: `decision_rule`

```diff
@@ -20,8 +20,48 @@
 from sklearn.pipeline import Pipeline
 from sklearn.preprocessing import StandardScaler
-model = Pipeline(steps=[
+import numpy as np
+from sklearn.base import ClassifierMixin, BaseEstimator, clone
+from sklearn.model_selection import cross_val_predict, StratifiedKFold
+from sklearn.linear_model import LogisticRegression
+from sklearn.pipeline import Pipeline
+from sklearn.preprocessing import StandardScaler
+class Wrapper(ClassifierMixin, BaseEstimator):
+    def __init__(self, estimator=None, n_folds=3, alpha=1.0, eps=1e-8):
+        self.estimator = estimator
+        self.n_folds = n_folds
+        self.alpha = alpha
+        self.eps = eps
+    def fit(self, X, y):
+        cv = StratifiedKFold(n_splits=self.n_folds, shuffle=True, random_state=42)
+        P_oof = cross_val_predict(self.estimator, X, y, cv=cv, method='predict_proba')
+        classes = np.unique(y)
+        n_classes = len(classes)
+        weights = np.ones(n_classes)
+        for i, c in enumerate(classes):
+            mask_true = (y == c)
+            mask_false = ~mask_true
+            if mask_true.sum() > 0 and mask_false.sum() > 0:
+                avg_true = P_oof[mask_true, i].mean()
+                avg_false = P_oof[mask_false, i].mean()
+                weights[i] = avg_true / max(avg_false, self.eps)
+        weights = weights / weights.mean()
+        self.weights_ = weights
+        self.classes_ = classes
+        self.fitted_estimator_ = clone(self.estimator)
+        self.fitted_estimator_.fit(X, y)
+        return self
+    def predict_proba(self, X):
+        P = self.fitted_estimator_.predict_proba(X)
+        P_adj = P * np.power(self.weights_, self.alpha)
+        P_adj = P_adj / P_adj.sum(axis=1, keepdims=True)
+        return P_adj
+    def predict(self, X):
+        proba = self.predict_proba(X)
+        return self.classes_[np.argmax(proba, axis=1)]
+base_pipeline = Pipeline(steps=[
     ('scaler', StandardScaler()),
     ('classifier', LogisticRegression(C=1.0, max_iter=2000, solver='lbfgs', multi_class='multinomial', penalty='l2', random_state=42))
 ])
+model = Wrapper(estimator=base_pipeline, n_folds=3, alpha=1.0, eps=1e-8)
 from sklearn.base import clone as _clone
 from sklearn.model_selection import StratifiedKFold as _StratifiedKFold
```

## Case 55
Requested action: `ensemble`

```diff
@@ -57,14 +57,42 @@
 preprocessor = ColumnTransformer(transformers=transformers, remainder='drop')
 from sklearn.ensemble import RandomForestClassifier
+from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier, VotingClassifier
+rf_clf = RandomForestClassifier(
+    n_estimators=400,
+    max_depth=12,
+    min_samples_leaf=5,
+    min_samples_split=10,
+    max_features='sqrt',
+    class_weight='balanced',
+    random_state=42,
+    n_jobs=-1
+)
+gb_clf = GradientBoostingClassifier(
+    n_estimators=200,
+    max_depth=5,
+    learning_rate=0.1,
+    subsample=0.8,
+    min_samples_leaf=5,
+    random_state=42
+)
+et_clf = ExtraTreesClassifier(
+    n_estimators=400,
+    max_depth=15,
+    min_samples_leaf=4,
+    min_samples_split=8,
+    max_features='sqrt',
+    class_weight='balanced',
+    random_state=42,
+    n_jobs=-1
+)
 model = Pipeline(steps=[
     ('preprocessor', preprocessor),
-    ('classifier', RandomForestClassifier(
-        n_estimators=400,
-        max_depth=12,
-        min_samples_leaf=5,
-        min_samples_split=10,
-        max_features='sqrt',
-        class_weight='balanced',
-        random_state=42,
+    ('classifier', VotingClassifier(
+        estimators=[
+            ('rf', rf_clf),
+            ('gb', gb_clf),
+            ('et', et_clf)
+        ],
+        voting='soft',
         n_jobs=-1
     ))
```

## Case 56
Requested action: `ALGORITHM_SELECTION`

```diff
@@ -4,7 +4,7 @@
 import json
 from sklearn.pipeline import Pipeline
+from sklearn.compose import ColumnTransformer
 from sklearn.impute import SimpleImputer
-from sklearn.preprocessing import OneHotEncoder
-from sklearn.ensemble import GradientBoostingClassifier
+from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, LabelEncoder
 RANDOM_SEED = 42
 random.seed(RANDOM_SEED)
@@ -14,19 +14,48 @@
 X = data.drop(columns=['Class'], errors='ignore')
 X = X.drop(columns=['StudyID', 'Age.3.categories'], errors='ignore')
+if y.dtype == 'object' or y.dtype.name == 'category':
+    le = LabelEncoder()
+    y = pd.Series(le.fit_transform(y), index=y.index, name='Class')
+for col in X.columns:
+    if X[col].dtype == 'object':
+        converted = pd.to_numeric(X[col], errors='coerce')
+        non_null_orig = X[col].notna().sum()
+        if non_null_orig > 0 and converted.notna().sum() > non_null_orig * 0.8:
+            X[col] = converted
 numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
 categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
-from sklearn.ensemble import GradientBoostingClassifier
+from xgboost import XGBClassifier
+n_classes = len(np.unique(y))
+transformers = []
+if numerical_cols:
+    num_pipe = Pipeline(steps=[
+        ('imputer', SimpleImputer(strategy='median'))
+    ])
+    transformers.append(('num', num_pipe, numerical_cols))
+if categorical_cols:
+    cat_pipe = Pipeline(steps=[
+        ('imputer', SimpleImputer(strategy='most_frequent')),
+        ('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
+    ])
+    transformers.append(('cat', cat_pipe, categorical_cols))
+preprocessor = ColumnTransformer(transformers=transformers, remainder='drop')
+if n_classes == 2:
+    xgb_params = dict(
+        n_estimators=500, max_depth=6, learning_rate=0.05,
+        subsample=0.85, colsample_bytree=0.85, min_child_weight=5,
+        reg_alpha=0.1, reg_lambda=1.5, gamma=0.1,
+        objective='binary:logistic', eval_metric='logloss', random_state=42
+    )
+else:
+    xgb_params = dict(
+        n_estimators=500, max_depth=6, learning_rate=0.05,
+        subsample=0.85, colsample_bytree=0.85, min_child_weight=5,
+        reg_alpha=0.1, reg_lambda=1.5, gamma=0.1,
+        objective='multi:softprob', num_class=n_classes,
+        eval_metric='mlogloss', random_state=42
+    )
 model = Pipeline(steps=[
-    ('imputer', SimpleImputer(strategy='most_frequent')),
-    ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=True)),
-    ('classifier', GradientBoostingClassifier(
-        n_estimators=200,
-        max_depth=5,
-        learning_rate=0.1,
-        subsample=0.8,
-        min_samples_split=5,
-        min_samples_leaf=2,
-        random_state=42
-    ))
+    ('preprocessor', preprocessor),
+    ('classifier', XGBClassifier(**xgb_params))
 ])
 from sklearn.base import clone as _clone
```

## Case 57
Requested action: `feature_selection`

```diff
@@ -10,4 +10,7 @@
 from sklearn.model_selection import StratifiedKFold
 from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
+from sklearn.feature_selection import SelectKBest, mutual_info_classif, VarianceThreshold
+from sklearn.ensemble import ExtraTreesClassifier
+from sklearn.feature_selection import SelectFromModel
 RANDOM_SEED = 42
 random.seed(RANDOM_SEED)
@@ -38,6 +41,12 @@
     X[numerical_cols] = scaler.fit_transform(X[numerical_cols])
 from sklearn.linear_model import LogisticRegression
+from sklearn.feature_selection import SelectKBest, mutual_info_classif, VarianceThreshold
+from sklearn.ensemble import ExtraTreesClassifier
+from sklearn.feature_selection import SelectFromModel
 model = Pipeline(steps=[
-    ('classifier', LogisticRegression(max_iter=1000, solver='lbfgs', multi_class='multinomial', random_state=42))
+    ('selector_kbest', SelectKBest(score_func=mutual_info_classif, k='all')),
+    ('selector_variance', VarianceThreshold()),
+    ('selector_from_model', SelectFromModel(ExtraTreesClassifier(random_state=42))),
+    ('classifier', LogisticRegression(max_iter=1000, solver='lbfgs', multi_class='multinomial', random_state=42, class_weight='balanced'))
 ])
 from sklearn.base import clone as _clone
```

## Case 58
Requested action: `decision_rule`

```diff
@@ -27,5 +27,53 @@
 X = X.drop(columns=features_to_drop, errors='ignore')
 from sklearn.ensemble import RandomForestClassifier
-model = ImbPipeline(steps=[
+from sklearn.base import BaseEstimator, ClassifierMixin
+import numpy as np
+from sklearn.model_selection import cross_val_predict
+class Wrapper(BaseEstimator, ClassifierMixin):
+    def __init__(self, estimator=None, threshold_class0=0.5, threshold_class1=0.5):
+        self.estimator = estimator
+        self.threshold_class0 = threshold_class0
+        self.threshold_class1 = threshold_class1
+        self.classes_ = None
+    def fit(self, X, y):
+        self.classes_ = np.unique(y)
+        oof_proba = cross_val_predict(self.estimator, X, y, cv=3, method='predict_proba')
+        proba_class1 = oof_proba[:, 1]
+        thresholds = [self.threshold_class0, self.threshold_class1]
+        best_score = 0
+        best_thresholds = thresholds
+        for t0 in np.linspace(0.3, 0.7, 5):
+            for t1 in np.linspace(0.3, 0.7, 5):
+                preds = np.where(proba_class1 >= t1, 1, 0)
+                recall_class0 = np.sum((preds == 0) & (y == 0)) / np.sum(y == 0)
+                recall_class1 = np.sum((preds == 1) & (y == 1)) / np.sum(y == 1)
+                score = 5 * (recall_class0 * recall_class1) / (4 * recall_class0 + recall_class1)
+                if score > best_score:
+                    best_score = score
+                    best_thresholds = [t0, t1]
+        self.threshold_class0 = best_thresholds[0]
+        self.threshold_class1 = best_thresholds[1]
+        self.estimator_.fit(X, y)
+        return self
+    def predict_proba(self, X):
+        proba = self.estimator_.predict_proba(X)
+        return proba
+    def predict(self, X):
+        proba = self.predict_proba(X)
+        proba_class1 = proba[:, 1]
+        predictions = np.where(proba_class1 >= self.threshold_class1, 1, 0)
+        return predictions
+    @property
+    def estimator_(self):
+        return self.estimator
+    @estimator_.setter
+    def estimator_(self, value):
+        self.estimator = value
+from sklearn.ensemble import RandomForestClassifier
+from sklearn.preprocessing import StandardScaler
+from sklearn.impute import SimpleImputer
+from imblearn.over_sampling import SMOTE
+from imblearn.pipeline import Pipeline as ImbPipeline
+base_pipeline = ImbPipeline(steps=[
     ('imputer', SimpleImputer()),
     ('scaler', StandardScaler()),
@@ -33,4 +81,5 @@
     ('classifier', RandomForestClassifier(n_estimators=100, max_depth=5, class_weight='balanced', random_state=42))
 ])
+model = Wrapper(estimator=base_pipeline)
 from sklearn.base import clone as _clone
 from sklearn.model_selection import StratifiedKFold as _StratifiedKFold
```

## Case 59
Requested action: `class_balancing`

```diff
@@ -8,5 +8,5 @@
 from sklearn.linear_model import LogisticRegression
 from imblearn.pipeline import Pipeline as ImbPipeline
-from imblearn.over_sampling import SMOTE
+from imblearn.under_sampling import RandomUnderSampler
 RANDOM_SEED = 42
 random.seed(RANDOM_SEED)
@@ -36,5 +36,5 @@
     ('preprocessor', preprocessor),
     ('scaler', StandardScaler()),
-    ('smote', SMOTE(k_neighbors=5, sampling_strategy='auto', random_state=42)),
+    ('undersample', RandomUnderSampler(sampling_strategy='auto', random_state=42)),
     ('classifier', LogisticRegression(C=1.0, penalty='l2', solver='lbfgs', max_iter=2000, random_state=42))
 ])
```

## Case 60
Requested action: `decision_rule`

```diff
@@ -25,4 +25,74 @@
     X[categorical_cols] = X[categorical_cols].fillna(X[categorical_cols].mode().iloc[0])
 from sklearn.linear_model import LogisticRegression
+from sklearn.base import ClassifierMixin, BaseEstimator
+from sklearn.model_selection import cross_val_predict
+from sklearn.base import clone
+import numpy as np
+import pandas as pd
+from sklearn.metrics import accuracy_score
+class Wrapper(ClassifierMixin, BaseEstimator):
+    def __init__(self, estimator=None, n_folds=3, random_state=42):
+        self.estimator = estimator
+        self.n_folds = n_folds
+        self.random_state = random_state
+    def fit(self, X, y):
+        est = clone(self.estimator)
+        try:
+            oof_proba = cross_val_predict(
+                est, 
+                X, 
+                y, 
+                cv=self.n_folds, 
+                method='predict_proba',
+                n_jobs=1
+            )
+        except Exception:
+            oof_proba = None
+        self.class_weights_ = np.ones(len(np.unique(y)))
+        if oof_proba is not None and oof_proba.shape[1] == len(np.unique(y)):
+            classes = np.unique(y)
+            label_to_idx = {c: i for i, c in enumerate(classes)}
+            y_idx = np.array([label_to_idx[label] for label in y])
+            w = np.ones(len(classes))
+            max_iter = 100
+            step_size = 0.1
+            for _ in range(max_iter):
+                weighted_proba = oof_proba * w
+                row_sums = weighted_proba.sum(axis=1, keepdims=True)
+                row_sums[row_sums == 0] = 1.0 # avoid div by zero
+                weighted_proba_norm = weighted_proba / row_sums
+                true_probs = weighted_proba_norm[np.arange(len(y)), y_idx]
+                grad = np.zeros(len(classes))
+                for i in range(len(y)):
+                    k = y_idx[i]
+                    denom = np.sum(weighted_proba[i])
+                    if denom == 0: continue
+                    if k == y_idx[i]:
+                         grad[k] += (1.0 / w[k]) - (oof_proba[i, k] / denom)
+                    for j in range(len(classes)):
+                        if j != y_idx[i]:
+                            grad[j] -= (oof_proba[i, j] / denom)
+                w += step_size * grad
+                w[w < 0.1] = 0.1
+                w = w / np.mean(w)
+            self.class_weights_ = w
+        self.estimator_ = clone(self.estimator)
+        self.estimator_.fit(X, y)
+        self.classes_ = self.estimator_.classes_
+        return self
+    def predict_proba(self, X):
+        proba = self.estimator_.predict_proba(X)
+        if len(self.classes_) != proba.shape[1]:
+             return proba
+        weighted = proba * self.class_weights_
+        row_sums = weighted.sum(axis=1, keepdims=True)
+        row_sums[row_sums == 0] = 1.0
+        weighted = weighted / row_sums
+        return weighted
+    def predict(self, X):
+        proba = self.predict_proba(X)
+        return self.classes_[np.argmax(proba, axis=1)]
+    def score(self, X, y, sample_weight=None):
+        return accuracy_score(y, self.predict(X), sample_weight=sample_weight)
 from sklearn.preprocessing import StandardScaler
 from sklearn.decomposition import PCA
@@ -34,18 +104,5 @@
     ('classifier', LogisticRegression(penalty='l2', max_iter=1000, random_state=42))
 ])
-param_distributions = {
-    'classifier__C': loguniform(1e-3, 1e3),
-    'feature_reducer__n_components': [0.8, 0.9, 0.95, 0.99, 15, 20, 25, 30]
-}
-model = RandomizedSearchCV(
-    base,
-    param_distributions=param_distributions,
-    n_iter=20,
-    cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
-    scoring='accuracy',
-    random_state=42,
-    n_jobs=1,
-    refit=True
-)
+model = Wrapper(estimator=base, n_folds=3, random_state=42)
 from sklearn.base import clone as _clone
 from sklearn.model_selection import StratifiedKFold as _StratifiedKFold
```

## Case 61
Requested action: `class_balancing`

```diff
@@ -8,7 +8,10 @@
 from sklearn.model_selection import StratifiedKFold
 from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
-from sklearn.pipeline import Pipeline
+from sklearn.pipeline import Pipeline as SklearnPipeline
 from sklearn.compose import ColumnTransformer
 from sklearn.preprocessing import OneHotEncoder
+from imblearn.pipeline import Pipeline as ImbPipeline
+from imblearn.over_sampling import SMOTE
+from imblearn.under_sampling import RandomUnderSampler
 import warnings
 warnings.filterwarnings('ignore')
@@ -26,10 +29,10 @@
 if categorical_cols is None:
     categorical_cols = []
-num_transformer = Pipeline(steps=[
+num_transformer = SklearnPipeline(steps=[
     ('imputer', KNNImputer(n_neighbors=5)),
     ('scaler', StandardScaler())
 ])
 if categorical_cols:
-    cat_transformer = Pipeline(steps=[
+    cat_transformer = SklearnPipeline(steps=[
         ('imputer', SimpleImputer(strategy='most_frequent')),
         ('onehot', OneHotEncoder(handle_unknown='ignore'))
@@ -48,6 +51,7 @@
     )
 from sklearn.linear_model import LogisticRegression
-model = Pipeline(steps=[
+model = ImbPipeline(steps=[
     ('preprocessor', preprocessor),
+    ('sampler', SMOTE(random_state=42)),
     ('classifier', LogisticRegression(max_iter=1000, solver='lbfgs', class_weight='balanced', random_state=42))
 ])
```

## Case 62
Requested action: `ensemble`

```diff
@@ -44,4 +44,8 @@
     ))
 ])
+from sklearn.ensemble import VotingClassifier
+from sklearn.svm import SVC
+from sklearn.linear_model import LogisticRegression
+from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier
 from sklearn.base import clone as _clone
 from sklearn.model_selection import StratifiedKFold as _StratifiedKFold
```

## Case 63
Requested action: `encoding_method`

```diff
@@ -4,4 +4,5 @@
 import json
 from sklearn.pipeline import Pipeline
+from sklearn.compose import ColumnTransformer
 from sklearn.preprocessing import OneHotEncoder
 from sklearn.ensemble import RandomForestClassifier
@@ -15,30 +16,38 @@
 numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
 categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
-if categorical_cols:
-    _steps = [('encoder', OneHotEncoder(handle_unknown='ignore')),
-              ('classifier', RandomForestClassifier(
-                  n_estimators=100,
-                  max_depth=None,
-                  random_state=42,
-                  class_weight='balanced'
-              ))]
+clf = RandomForestClassifier(
+    n_estimators=200,
+    max_depth=None,
+    min_samples_split=5,
+    random_state=42,
+    class_weight='balanced',
+    n_jobs=-1
+)
+if categorical_cols and numerical_cols:
+    preprocessor = ColumnTransformer(
+        transformers=[
+            ('num', 'passthrough', numerical_cols),
+            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols)
+        ],
+        remainder='drop'
+    )
+    model = Pipeline(steps=[
+        ('preprocessor', preprocessor),
+        ('classifier', clf)
+    ])
+elif categorical_cols:
+    preprocessor = ColumnTransformer(
+        transformers=[
+            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols)
+        ]
+    )
+    model = Pipeline(steps=[
+        ('preprocessor', preprocessor),
+        ('classifier', clf)
+    ])
 else:
-    _steps = [('classifier', RandomForestClassifier(
-        n_estimators=100,
-        max_depth=None,
-        random_state=42,
-        class_weight='balanced'
-    ))]
-from sklearn.ensemble import RandomForestClassifier
-from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier, VotingClassifier
-_rf_clf = RandomForestClassifier(n_estimators=100, max_depth=None, random_state=42, class_weight='balanced', n_jobs=-1)
-_gb_clf = GradientBoostingClassifier(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42)
-_et_clf = ExtraTreesClassifier(n_estimators=100, max_depth=None, random_state=42, class_weight='balanced', n_jobs=-1)
-_voting_clf = VotingClassifier(
-    estimators=[('rf', _rf_clf), ('gb', _gb_clf), ('et', _et_clf)],
-    voting='soft'
-)
-_model_steps = [('encoder', OneHotEncoder(handle_unknown='ignore')), ('classifier', _voting_clf)]
-model = Pipeline(steps=_model_steps)
+    model = Pipeline(steps=[
+        ('classifier', clf)
+    ])
 from sklearn.base import clone as _clone
 from sklearn.model_selection import StratifiedKFold as _StratifiedKFold
```

## Case 64
Requested action: `feature_selection`

```diff
@@ -10,5 +10,8 @@
 from sklearn.model_selection import StratifiedKFold
 from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
-from sklearn.ensemble import RandomForestClassifier
+from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
+from sklearn.linear_model import LogisticRegression
+from sklearn.ensemble import VotingClassifier
+from sklearn.feature_selection import SelectKBest, mutual_info_classif
 RANDOM_SEED = 42
 random.seed(RANDOM_SEED)
@@ -49,4 +52,8 @@
 from sklearn.linear_model import LogisticRegression
 from sklearn.ensemble import VotingClassifier
+from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
+from sklearn.linear_model import LogisticRegression
+from sklearn.ensemble import VotingClassifier
+from sklearn.feature_selection import SelectKBest, mutual_info_classif
 rf_clf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
 et_clf = ExtraTreesClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
@@ -57,6 +64,8 @@
     n_jobs=-1
 )
+selector = SelectKBest(score_func=mutual_info_classif, k=15)
 model = Pipeline(steps=[
     ('preprocessor', preprocessor),
+    ('selector', selector),
     ('classifier', voting_clf)
 ])
```

## Case 65
Requested action: `HYPERPARAMETERS`

```diff
@@ -6,6 +6,6 @@
 from sklearn.pipeline import Pipeline
 from sklearn.compose import ColumnTransformer
-from sklearn.impute import KNNImputer, SimpleImputer
-from sklearn.preprocessing import OneHotEncoder, RobustScaler, OrdinalEncoder
+from sklearn.impute import SimpleImputer
+from sklearn.preprocessing import RobustScaler, OrdinalEncoder, LabelEncoder
 from sklearn.base import clone
 from sklearn.model_selection import StratifiedKFold
@@ -16,7 +16,10 @@
 data = pd.read_csv('data.csv')
 data = data.dropna(subset=['band_type'])
-y = data['band_type']
+y_raw = data['band_type'].copy()
 X = data.drop(columns=['band_type'], errors='ignore')
 X = X.drop(columns=['job_number', 'ink_color', 'cylinder_division', 'customer'], errors='ignore')
+le = LabelEncoder()
+y = le.fit_transform(y_raw)
+y = pd.Series(y, index=y_raw.index, name='band_type')
 X['ink_solvent_ratio'] = (X['ink_pct'] / X['solvent_pct'].replace(0, np.nan)).fillna(0)
 X['varnish_ink_ratio'] = (X['varnish_pct'] / X['ink_pct'].replace(0, np.nan)).fillna(0)
@@ -39,5 +42,5 @@
 categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
 num_pipeline = Pipeline(steps=[
-    ('imputer', KNNImputer(n_neighbors=5)),
+    ('imputer', SimpleImputer(strategy='median')),
     ('scaler', RobustScaler())
 ])
@@ -52,8 +55,31 @@
 preprocessor = ColumnTransformer(transformers=transformers, remainder='drop')
 from sklearn.ensemble import RandomForestClassifier
-model = Pipeline(steps=[
+from sklearn.model_selection import RandomizedSearchCV
+from scipy.stats import randint
+base = Pipeline(steps=[
     ('preprocessor', preprocessor),
-    ('classifier', RandomForestClassifier(n_estimators=100, max_depth=None, random_state=42))
+    ('classifier', RandomForestClassifier(
+        n_estimators=100,
+        max_depth=12,
+        min_samples_leaf=3,
+        random_state=42,
+        n_jobs=-1
+    ))
 ])
+model = RandomizedSearchCV(
+    base,
+    param_distributions={
+        'classifier__n_estimators': [100, 200],
+        'classifier__max_depth': [8, 12, 16],
+        'classifier__min_samples_leaf': [2, 4, 6],
+        'classifier__max_features': ['sqrt', 0.5]
+    },
+    n_iter=8,
+    cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
+    scoring='accuracy',
+    random_state=42,
+    n_jobs=-1,
+    refit=True
+)
 from sklearn.base import clone as _clone
 from sklearn.model_selection import StratifiedKFold as _StratifiedKFold
```

## Case 66
Requested action: `ensemble`

```diff
@@ -40,5 +40,12 @@
     X[numerical_cols] = robust_scaler.fit_transform(X[numerical_cols])
 from sklearn.ensemble import RandomForestClassifier
-model = RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_split=8, min_samples_leaf=4, max_features='sqrt', class_weight='balanced', random_state=42, n_jobs=-1)
+from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier
+from sklearn.svm import SVC
+from sklearn.linear_model import LogisticRegression
+from sklearn.ensemble import VotingClassifier, StackingClassifier
+rf = RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_split=8, min_samples_leaf=4, max_features='sqrt', class_weight='balanced', random_state=42, n_jobs=-1)
+gb = GradientBoostingClassifier(n_estimators=200, learning_rate=0.1, max_depth=3, random_state=42)
+et = ExtraTreesClassifier(n_estimators=200, max_depth=5, min_samples_split=8, min_samples_leaf=4, class_weight='balanced', random_state=42, n_jobs=-1)
+model = Pipeline([('classifier', VotingClassifier(estimators=[('rf', rf), ('gb', gb), ('et', et)], voting='soft'))])
 from sklearn.base import clone as _clone
 from sklearn.model_selection import StratifiedKFold as _StratifiedKFold
```

## Case 67
Requested action: `feature_selection`

```diff
@@ -7,8 +7,9 @@
 from sklearn.pipeline import Pipeline
 from sklearn.compose import ColumnTransformer
-from sklearn.ensemble import RandomForestClassifier
+from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
 from sklearn.base import BaseEstimator, TransformerMixin
 from sklearn.model_selection import StratifiedKFold
 from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
+from sklearn.feature_selection import SelectKBest, mutual_info_classif, VarianceThreshold, SelectFromModel
 RANDOM_SEED = 42
 random.seed(RANDOM_SEED)
@@ -58,4 +59,6 @@
 model = Pipeline([
     ('preprocessor', preprocessor),
+    ('variance_filter', VarianceThreshold(threshold=0.01)),
+    ('feature_select', SelectKBest(score_func=mutual_info_classif, k=8)),
     ('classifier', RandomForestClassifier(n_estimators=100, max_depth=5, min_samples_split=5, random_state=42))
 ])
```

## Case 68
Requested action: `class_balancing`

```diff
@@ -7,4 +7,6 @@
 from sklearn.preprocessing import RobustScaler
 from sklearn.impute import SimpleImputer
+from imblearn.over_sampling import SMOTE
+from imblearn.pipeline import Pipeline as ImbPipeline
 RANDOM_SEED = 42
 random.seed(RANDOM_SEED)
@@ -25,5 +27,10 @@
 from sklearn.ensemble import HistGradientBoostingClassifier
 from sklearn.ensemble import GradientBoostingClassifier
-model = GradientBoostingClassifier(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42)
+model = ImbPipeline([
+    ('impute', SimpleImputer(strategy='median')),
+    ('scale', RobustScaler()),
+    ('smote', SMOTE(random_state=RANDOM_SEED)),
+    ('classifier', HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_leaf_nodes=31, random_state=RANDOM_SEED, class_weight='balanced'))
+])
 from sklearn.base import clone as _clone
 from sklearn.model_selection import StratifiedKFold as _StratifiedKFold
```

## Case 69
Requested action: `HYPERPARAMETERS`

```diff
@@ -13,4 +13,6 @@
 random.seed(RANDOM_SEED)
 np.random.seed(RANDOM_SEED)
+from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
+from scipy.stats import loguniform, randint
 data = pd.read_csv('data.csv')
 data = data.dropna(subset=['class'])
@@ -46,9 +48,24 @@
     remainder='drop'
 )
-model = ImbPipeline(steps=[
+base = ImbPipeline(steps=[
     ('preprocessor', preprocessor),
     ('sampler', SMOTE(random_state=42)),
     ('classifier', LogisticRegression(max_iter=1000, class_weight='balanced', solver='liblinear', random_state=42))
 ])
+param_distributions = {
+    'classifier__C': loguniform(1e-3, 1e3),
+    'classifier__penalty': ['l1', 'l2'],
+    'classifier__max_iter': randint(200, 3000),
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
 from sklearn.base import clone as _clone
 from sklearn.model_selection import StratifiedKFold as _StratifiedKFold
```

## Case 70
Requested action: `derived_features`

```diff
@@ -24,5 +24,28 @@
 print(f"Categorical columns: {len(categorical_cols)}")
 print(f"Numerical columns: {len(numerical_cols)}")
-print("Feature engineering strategy: One-Hot Encoding (inside Pipeline)")
+first30_cols = [f'attribute_{i}' for i in range(1, 31)]   # exon-side positions
+last30_cols  = [f'attribute_{i}' for i in range(31, 61)]  # intron-side positions
+X['feat_gt_start'] = ((X['attribute_1'] == 'G') & (X['attribute_2'] == 'T')).astype(int)
+X['feat_ag_end'] = ((X['attribute_59'] == 'A') & (X['attribute_60'] == 'G')).astype(int)
+X['feat_gc_exon'] = X[first30_cols].isin(['G', 'C']).sum(axis=1)
+X['feat_gc_intron'] = X[last30_cols].isin(['G', 'C']).sum(axis=1)
+X['feat_gc_diff'] = X['feat_gc_exon'] - X['feat_gc_intron']
+X['feat_high_gc_exon'] = (X['feat_gc_exon'] > 18).astype(int)
+X['feat_high_gc_intron'] = (X['feat_gc_intron'] > 18).astype(int)
+X['feat_gt_x_highgc_exon'] = X['feat_gt_start'] * X['feat_high_gc_exon']
+X['feat_ag_x_highgc_intron'] = X['feat_ag_end'] * X['feat_high_gc_intron']
+X['feat_gc_asym_high'] = (X['feat_gc_diff'] > 3).astype(int)
+X['feat_pos31_GorT'] = X['attribute_31'].isin(['G', 'T']).astype(int)
+X['feat_pos32_T'] = (X['attribute_32'] == 'T').astype(int)
+X['feat_donor_motif'] = X['feat_gt_start'] * X['feat_pos31_GorT']
+X['feat_acceptor_motif'] = X['feat_pos32_T'] * X['feat_ag_end']
+X['feat_pur_exon'] = X[first30_cols].isin(['A', 'G']).sum(axis=1)
+X['feat_pyr_intron'] = X[last30_cols].isin(['C', 'T']).sum(axis=1)
+X['feat_pur_pyr_diff'] = (X['feat_pur_exon'] - X['feat_pyr_intron']).astype(int)
+print(f"Derived features added: 15 (feat_gt_start, feat_ag_end, feat_gc_exon, feat_gc_intron, feat_gc_diff,"
+      f" feat_high_gc_exon, feat_high_gc_intron, feat_gt_x_highgc_exon, feat_ag_x_highgc_intron,"
+      f" feat_gc_asym_high, feat_pos31_GorT, feat_pos32_T, feat_donor_motif, feat_acceptor_motif,"
+      f" feat_pur_exon, feat_pyr_intron, feat_pur_pyr_diff)")
+print(f"Total feature columns: {X.shape[1]}")
 from sklearn.ensemble import RandomForestClassifier
 from sklearn.pipeline import Pipeline
```

## Case 71
Requested action: `class_balancing`

```diff
@@ -11,4 +11,5 @@
 from sklearn.ensemble import RandomForestClassifier
 from imblearn.over_sampling import SMOTE
+from imblearn.under_sampling import RandomUnderSampler
 from imblearn.pipeline import Pipeline as ImbPipeline
 RANDOM_SEED = 42
@@ -69,4 +70,5 @@
     ('preprocessor', preprocessor),
     ('smote', SMOTE(random_state=42)),
+    ('under', RandomUnderSampler(random_state=42)),
     ('clf', RandomForestClassifier(n_estimators=200, max_depth=8, min_samples_split=5, min_samples_leaf=2, class_weight='balanced', random_state=42))
 ])
```

## Case 72
Requested action: `ALGORITHM_SELECTION`

```diff
@@ -33,5 +33,6 @@
     scaler = RobustScaler()
     X[numerical_cols] = scaler.fit_transform(X[numerical_cols])
-model = LogisticRegression(max_iter=1000, class_weight='balanced', solver='lbfgs')
+from xgboost import XGBClassifier
+model = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
 from sklearn.base import clone as _clone
 from sklearn.model_selection import StratifiedKFold as _StratifiedKFold
```

## Case 73
Requested action: `ALGORITHM_SELECTION`

```diff
@@ -30,9 +30,6 @@
         ('scaler', StandardScaler(), list(set(X.columns) - set(log1p_features)))
     ])
-from sklearn.linear_model import LogisticRegression
-model = Pipeline(steps=[
-    ('preprocessor', preprocessor),
-    ('classifier', LogisticRegression(C=1.0, penalty='l2', solver='lbfgs', max_iter=2000, class_weight='balanced', random_state=RANDOM_SEED))
-])
+from sklearn.ensemble import GradientBoostingClassifier
+model = GradientBoostingClassifier(learning_rate=0.1, n_estimators=100, max_depth=3, random_state=42)
 from sklearn.base import clone as _clone
 from sklearn.model_selection import StratifiedKFold as _StratifiedKFold
```

## Case 74
Requested action: `derived_features`

```diff
@@ -7,5 +7,5 @@
 from sklearn.compose import ColumnTransformer
 from sklearn.impute import KNNImputer, SimpleImputer
-from sklearn.preprocessing import OneHotEncoder, RobustScaler
+from sklearn.preprocessing import OneHotEncoder, RobustScaler, OrdinalEncoder
 from sklearn.base import clone
 from sklearn.model_selection import StratifiedKFold
@@ -45,5 +45,5 @@
     cat_pipeline = Pipeline(steps=[
         ('imputer', SimpleImputer(strategy='most_frequent')),
-        ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
+        ('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
     ])
     transformers = [('num', num_pipeline, numerical_cols), ('cat', cat_pipeline, categorical_cols)]
```

## Case 75
Requested action: `feature_selection`

```diff
@@ -7,4 +7,5 @@
 from sklearn.linear_model import LogisticRegression
 from sklearn.impute import SimpleImputer
+from sklearn.feature_selection import SelectKBest, mutual_info_classif
 RANDOM_SEED = 42
 random.seed(RANDOM_SEED)
@@ -31,5 +32,6 @@
 steps = [
     ('imputer', SimpleImputer(strategy='median')),
-    ('scaler', scaler),
+    ('scaler', StandardScaler()),
+    ('select', SelectKBest(mutual_info_classif, k=20)),
     ('classifier', LogisticRegression(max_iter=10000, C=1.0, random_state=42, solver='lbfgs'))
 ]
```

## Case 76
Requested action: `HYPERPARAMETERS`

```diff
@@ -11,4 +11,6 @@
 random.seed(RANDOM_SEED)
 np.random.seed(RANDOM_SEED)
+from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
+from scipy.stats import loguniform, randint
 data = pd.read_csv('data.csv')
 y = data['class']
@@ -31,5 +33,24 @@
         return np.clip(X_arr, self.lower_, self.upper_)
 from sklearn.svm import SVC
-model = SVC(kernel='rbf', C=3.0, gamma='scale', class_weight='balanced', cache_size=500, random_state=42)
+base = Pipeline([
+    ('clipper', IQRClipper()),
+    ('power', PowerTransformer(method='yeo-johnson')),
+    ('scaler', RobustScaler()),
+    ('classifier', SVC(kernel='rbf', class_weight='balanced', cache_size=500, random_state=42))
+])
+param_distributions = {
+    'classifier__C': loguniform(1e-2, 1e3),
+    'classifier__gamma': loguniform(1e-4, 1e0)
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
 from sklearn.base import clone as _clone
 from sklearn.model_selection import StratifiedKFold as _StratifiedKFold
```

## Case 77
Requested action: `scaling_method`

```diff
@@ -3,5 +3,5 @@
 import pandas as pd
 import json
-from sklearn.preprocessing import RobustScaler, LabelEncoder
+from sklearn.preprocessing import PowerTransformer, LabelEncoder
 from sklearn.pipeline import Pipeline
 from sklearn.linear_model import LogisticRegression
@@ -20,5 +20,14 @@
 categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
 from sklearn.ensemble import RandomForestClassifier
-model = RandomForestClassifier(n_estimators=500, max_depth=10, min_samples_split=5, min_samples_leaf=3, max_features='sqrt', class_weight='balanced', random_state=42)
+from sklearn.ensemble import RandomForestClassifier
+from sklearn.preprocessing import PowerTransformer
+from imblearn.pipeline import Pipeline as ImbPipeline
+from imblearn.over_sampling import SMOTE
+from sklearn.linear_model import LogisticRegression
+model = ImbPipeline([
+    ('scaler', PowerTransformer()),
+    ('smote', SMOTE(k_neighbors=5, random_state=42)),
+    ('classifier', LogisticRegression(max_iter=2000, random_state=42, class_weight='balanced'))
+])
 from sklearn.base import clone as _clone
 from sklearn.model_selection import StratifiedKFold as _StratifiedKFold
```

## Case 78
Requested action: `ALGORITHM_SELECTION`

```diff
@@ -33,10 +33,6 @@
     remainder='drop'
 )
-from sklearn.linear_model import LogisticRegression
-model = Pipeline(steps=[
-    ('preprocessor', preprocessor),
-    ('scaler', StandardScaler()),
-    ('classifier', LogisticRegression(max_iter=10000, C=1.0, multi_class='multinomial', random_state=42))
-])
+from sklearn.ensemble import RandomForestClassifier
+model = RandomForestClassifier(n_estimators=500, max_depth=18, min_samples_split=4, min_samples_leaf=2, max_features='sqrt', class_weight='balanced', n_jobs=-1, random_state=42)
 from sklearn.base import clone as _clone
 from sklearn.model_selection import StratifiedKFold as _StratifiedKFold
```

## Case 79
Requested action: `decision_rule`

```diff
@@ -9,4 +9,5 @@
 from sklearn.model_selection import StratifiedKFold
 from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
+from sklearn.pipeline import Pipeline
 RANDOM_SEED = 42
 random.seed(RANDOM_SEED)
@@ -19,18 +20,20 @@
 numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
 categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
+if y.dtype == 'object' or y.nunique() > 2:
+    y = y.astype('category').cat.codes
+if X.isnull().any().any():
+    X = X.fillna(method='ffill').fillna(method='bfill').fillna(0)
+assert X.isnull().sum().sum() == 0, "NaN present in features after imputation"
+numeric_transformer = SimpleImputer(strategy='median')
+categorical_transformer = Pipeline(steps=[
+    ('imputer', SimpleImputer(strategy='most_frequent')),
+    ('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
+])
 preprocessor = ColumnTransformer(
     transformers=[
-        ('num', SimpleImputer(strategy='median'), numerical_cols),
-        ('cat', SimpleImputer(strategy='most_frequent'), categorical_cols)
-    ],
-    remainder='passthrough'
-)
-model = HistGradientBoostingClassifier(
-    max_iter=100,
-    learning_rate=0.1,
-    max_leaf_nodes=31,
-    categorical_features=[i for i in range(X.shape[1])],
-    random_state=42
-)
+        ('num', numeric_transformer, numerical_cols),
+        ('cat', categorical_transformer, categorical_cols)
+    ])
+model = HistGradientBoostingClassifier(random_state=RANDOM_SEED, max_iter=1000)
 from sklearn.base import clone as _clone
 from sklearn.model_selection import StratifiedKFold as _StratifiedKFold
```

## Case 80
Requested action: `derived_features`

```diff
@@ -20,13 +20,4 @@
 numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
 categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
-missingness_threshold = 0.1
-indicator_cols = []
-for col in X.columns:
-    missing_ratio = X[col].isna().mean()
-    if missing_ratio > missingness_threshold:
-        indicator_name = f"{col}_is_missing"
-        X[indicator_name] = X[col].isna().astype(int)
-        indicator_cols.append(indicator_name)
-numerical_cols = numerical_cols + [col for col in indicator_cols if col not in numerical_cols]
 le = LabelEncoder()
 y = le.fit_transform(y_raw)
```

## Case 81
Requested action: `ensemble`

```diff
@@ -64,7 +64,24 @@
 )
 from sklearn.linear_model import LogisticRegression
+from sklearn.linear_model import LogisticRegression
+from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier, VotingClassifier, StackingClassifier
+from sklearn.svm import SVC
+from sklearn.pipeline import Pipeline
+from sklearn.preprocessing import StandardScaler
+lr_member = LogisticRegression(max_iter=1000, multi_class='multinomial', solver='lbfgs', C=1.0, random_state=42)
+rf_member = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42)
+et_member = ExtraTreesClassifier(n_estimators=100, n_jobs=-1, random_state=42)
+ensemble = VotingClassifier(
+    estimators=[
+        ('lr', lr_member),
+        ('rf', rf_member),
+        ('et', et_member)
+    ],
+    voting='soft',
+    n_jobs=-1
+)
 model = Pipeline([
     ('preprocessor', preprocessor),
-    ('classifier', LogisticRegression(max_iter=1000, multi_class='multinomial', solver='lbfgs', C=1.0, random_state=42))
+    ('classifier', ensemble)
 ])
 from sklearn.base import clone as _clone
```

## Case 82
Requested action: `ensemble`

```diff
@@ -19,18 +19,12 @@
 numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
 categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
-if categorical_cols:
-    X[categorical_cols] = SimpleImputer().fit_transform(X[categorical_cols])
-X[numerical_cols] = SimpleImputer().fit_transform(X[numerical_cols])
+X[categorical_cols] = X[categorical_cols].fillna('missing')
+X[numerical_cols] = X[numerical_cols].fillna(X[numerical_cols].mean())
+assert X.isnull().sum().sum() == 0, "Data still contains NaN values after imputation"
 le = LabelEncoder()
 y = le.fit_transform(y)
 features_to_drop = ['V3', 'V4', 'V5', 'V6', 'V7', 'V16', 'V19', 'V20', 'V21', 'V24', 'V25', 'V26', 'V29', 'V30', 'V32', 'V33', 'V34', 'V35', 'V38', 'V40', 'V41']
 X = X.drop(columns=features_to_drop, errors='ignore')
-from sklearn.ensemble import RandomForestClassifier
-model = ImbPipeline(steps=[
-    ('imputer', SimpleImputer()),
-    ('scaler', StandardScaler()),
-    ('sampler', SMOTE(random_state=42)),
-    ('classifier', RandomForestClassifier(n_estimators=100, max_depth=5, class_weight='balanced', random_state=42))
-])
+model = RandomForestClassifier(random_state=RANDOM_SEED)
 from sklearn.base import clone as _clone
 from sklearn.model_selection import StratifiedKFold as _StratifiedKFold
```

## Case 83
Requested action: `HYPERPARAMETERS`

```diff
@@ -3,10 +3,11 @@
 import numpy as np
 import json
+import time
 from sklearn.ensemble import RandomForestClassifier
 from sklearn.pipeline import Pipeline
 from sklearn.compose import ColumnTransformer
-from sklearn.preprocessing import OneHotEncoder
+from sklearn.preprocessing import OneHotEncoder, LabelEncoder
 from sklearn.base import BaseEstimator, TransformerMixin, clone
-from sklearn.model_selection import StratifiedKFold
+from sklearn.model_selection import StratifiedKFold, train_test_split
 from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
 RANDOM_SEED = 42
@@ -14,9 +15,21 @@
 np.random.seed(RANDOM_SEED)
 data = pd.read_csv('data.csv')
-y = data['Class']
+y_raw = data['Class']
 X = data.drop(columns=['Class'])
 X = X.drop(columns=['StudyID', 'Age.3.categories'], errors='ignore')
-rare_values = ['D', 'N', 'S']
+le = LabelEncoder()
+y = le.fit_transform(y_raw)
+y = y.astype(int)
+X = X.fillna(X.median(numeric_only=True))
+X = X.fillna('')
+for col in X.columns:
+    if X[col].dtype == object:
+        X[col] = X[col].fillna('')
+X = X.fillna(0)
+categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
+numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
 class RareValueReplacer(BaseEstimator, TransformerMixin):
+    def __init__(self, rare_values=None):
+        self.rare_values = rare_values or []
     def fit(self, X, y=None):
         return self
@@ -24,13 +37,12 @@
         X = X.copy()
         for col in X.columns:
-            X[col] = X[col].replace(rare_values, 'Rare')
+            if X[col].dtype == object or str(X[col].dtype) == 'category':
+                X[col] = X[col].replace(self.rare_values, 'Rare')
         return X
-categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
-numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
 if categorical_cols:
     preprocessor = ColumnTransformer(
         transformers=[
             ('cat', Pipeline([
-                ('rare_replace', RareValueReplacer()),
+                ('rare_replace', RareValueReplacer(rare_values=['D', 'N', 'S'])),
                 ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
             ]), categorical_cols)
@@ -43,5 +55,13 @@
 model = Pipeline(steps=[
     ('preprocessor', preprocessor),
-    ('classifier', RandomForestClassifier(n_estimators=200, max_depth=None, min_samples_split=5, min_samples_leaf=2, n_jobs=-1, random_state=42))
+    ('classifier', RandomForestClassifier(
+        n_estimators=100,
+        max_depth=10,
+        min_samples_split=5,
+        min_samples_leaf=2,
+        max_features='sqrt',
+        n_jobs=1,
+        random_state=42
+    ))
 ])
 from sklearn.base import clone as _clone
```

## Case 84
Requested action: `feature_selection`

```diff
@@ -9,4 +9,5 @@
 from sklearn.model_selection import StratifiedKFold
 from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
+from sklearn.feature_selection import SelectKBest, mutual_info_classif
 from xgboost import XGBClassifier
 RANDOM_SEED = 42
@@ -56,6 +57,8 @@
     n_jobs=1
 )
+feature_selector = SelectKBest(score_func=mutual_info_classif, k=20)
 base = Pipeline([
     ('preprocessor', preprocessor),
+    ('selector', feature_selector),
     ('classifier', base_classifier)
 ])
```

## Case 85
Requested action: `derived_features`

```diff
@@ -7,4 +7,6 @@
 from sklearn.model_selection import StratifiedKFold
 from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
+from sklearn.impute import SimpleImputer
+from sklearn.pipeline import Pipeline
 RANDOM_SEED = 42
 random.seed(RANDOM_SEED)
@@ -17,10 +19,14 @@
 low_variance_features = ['V4', 'V6', 'V19', 'V20', 'V21', 'V24', 'V25', 'V26', 'V29', 'V32', 'V40', 'V41']
 X = X.drop(columns=low_variance_features, errors='ignore')
-numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
-categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
-if categorical_cols:
-    from sklearn.impute import SimpleImputer
-    imputer = SimpleImputer(strategy='most_frequent')
-    X[categorical_cols] = imputer.fit_transform(X[categorical_cols])
+X['TOTAL_POLARITY'] = X['V1'] + X['V2']
+X['HBD_HBA_PROXY'] = X['V3'] * X['V5']
+X['LOGP_LOGS_RATIO'] = X['V8'] / (X['V9'] + 1e-8)
+X['MW_PER_ROTATABLE_BOND'] = X['V15'] / (X['V7'] + 1e-8)
+X['TPSA_PER_MW'] = X['V8'] / (X['V15'] + 1e-8)
+X['HAS_HETEROATOM'] = (X['V23'] > 0).astype(int)
+X['MULTIPLE_HETEROATOM'] = (X['V23'] > 1).astype(int)
+X['ALIPHATIC_AROMATIC_RATIO'] = X['V23'] / (X['V23'] + X['V3'] + 1e-8)
+X['CHARGE_MAGNITUDE_SQ'] = X['V12'] ** 2
+X['FLEXIBILITY_INDEX'] = X['V7'] * X['V5']
 model = LogisticRegression(max_iter=1000, C=1.0, solver='lbfgs', class_weight='balanced', random_state=42)
 from sklearn.base import clone as _clone
```

## Case 86
Requested action: `ensemble`

```diff
@@ -33,8 +33,20 @@
 assert len(X) == len(y), "X and y length mismatch"
 from sklearn.ensemble import RandomForestClassifier
+from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, StackingClassifier
+from sklearn.svm import SVC
+from sklearn.linear_model import LogisticRegression
 model = Pipeline(steps=[
     ('imputer', SimpleImputer(strategy='median')),
     ('scaler', StandardScaler()),
-    ('classifier', RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_leaf=5, random_state=42))
+    ('stacker', StackingClassifier(
+        estimators=[
+            ('rf', RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_leaf=5, random_state=42, n_jobs=-1)),
+            ('gb', GradientBoostingClassifier(n_estimators=150, max_depth=4, learning_rate=0.1, subsample=0.8, random_state=42)),
+            ('svc', SVC(kernel='rbf', C=10, gamma='scale', random_state=42, probability=True))
+        ],
+        final_estimator=LogisticRegression(max_iter=1000, random_state=42),
+        cv=3,
+        passthrough=False
+    ))
 ])
 from sklearn.base import clone as _clone
```

## Case 87
Requested action: `ensemble`

```diff
@@ -58,9 +58,16 @@
 scaler = StandardScaler()
 from sklearn.ensemble import RandomForestClassifier
+from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier
+from sklearn.linear_model import LogisticRegression
+from sklearn.ensemble import VotingClassifier
 sampler = SMOTE(random_state=42)
+rf_clf = RandomForestClassifier(n_estimators=100, max_depth=None, random_state=42)
+gb_clf = GradientBoostingClassifier(random_state=42)
+et_clf = ExtraTreesClassifier(n_estimators=100, random_state=42)
+lr_clf = LogisticRegression(max_iter=1000, random_state=42)
 model = ImbPipeline(steps=[
     ('scaler', scaler),
     ('sampler', sampler),
-    ('classifier', RandomForestClassifier(n_estimators=100, max_depth=None, random_state=42))
+    ('classifier', VotingClassifier(estimators=[('rf', rf_clf), ('gb', gb_clf), ('et', et_clf), ('lr', lr_clf)], voting='soft'))
 ])
 from sklearn.base import clone as _clone
```

## Case 88
Requested action: `feature_selection`

```diff
@@ -6,4 +6,6 @@
 from sklearn.linear_model import LogisticRegression
 from sklearn.pipeline import Pipeline
+from sklearn.feature_selection import SelectKBest, mutual_info_classif
+from sklearn.ensemble import RandomForestClassifier, StackingClassifier
 RANDOM_SEED = 42
 random.seed(RANDOM_SEED)
@@ -24,5 +26,11 @@
 from sklearn.pipeline import Pipeline
 from sklearn.preprocessing import StandardScaler
+from sklearn.linear_model import LogisticRegression
+from sklearn.pipeline import Pipeline
+from sklearn.preprocessing import StandardScaler
+from sklearn.feature_selection import SelectKBest, mutual_info_classif
+from sklearn.ensemble import RandomForestClassifier, StackingClassifier
 model = Pipeline(steps=[
+    ('selector', SelectKBest(score_func=mutual_info_classif, k=43)),
     ('scaler', StandardScaler()),
     ('stacker', StackingClassifier(
```

## Case 89
Requested action: `derived_features`

```diff
@@ -15,7 +15,19 @@
 X = data.drop(columns=['class'])
 numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
-categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
 le = LabelEncoder()
 y = le.fit_transform(y)
+low_order_energy = (X['att1']**2 + X['att2']**2 + X['att3']**2 + X['att4']**2 + X['att5']**2)
+high_order_energy = (X['att30']**2 + X['att31']**2 + X['att32']**2 + X['att33']**2 + X['att34']**2)
+X['zernike_low_high_ratio_global'] = low_order_energy / (high_order_energy + 1e-8)
+X['symmetry_ratio_att2_vs_att4'] = X['att2'] / (X['att4'] + 1e-8)
+X['aspect_proxy_diff'] = X['att4'] - X['att3']
+X['hole_indicator_prod'] = X['att36'] * X['att37']
+X['slant_diff_att5_att6'] = X['att5'] - X['att6']
+X['is_complex_shape'] = (high_order_energy > 500).astype(int)
+X['seven_vs_one_ratio'] = X['att10'] / (X['att9'] + 1e-8)
+mid_order_energy = (X['att20']**2 + X['att21']**2 + X['att22']**2)
+X['straightness_ratio'] = low_order_energy / (mid_order_energy + 1e-8)
+X['detail_x_symmetry'] = X['att36'] * X['att2']
+X['high_order_delta'] = X['att40'] - X['att39']
 from sklearn.linear_model import LogisticRegression
 import numpy as np
@@ -40,5 +52,5 @@
         best_acc = 0.0
         import random
-        random.seed(42) # Fixed seed for reproducibility in tuning
+        random.seed(42) 
         for _ in range(50):
             weights = np.random.uniform(0.5, 1.5, size=n_classes)
```

## Case 90
Requested action: `decision_rule`

```diff
@@ -42,4 +42,80 @@
     ('classifier', classifier)
 ])
+from sklearn.base import BaseEstimator, ClassifierMixin
+from sklearn.model_selection import cross_val_predict
+from sklearn.metrics import f1_score
+import numpy as np
+import pandas as pd
+class Wrapper(ClassifierMixin, BaseEstimator):
+    def __init__(self, estimator=None, n_folds_threshold=3):
+        self.estimator = estimator
+        self.n_folds_threshold = n_folds_threshold
+    def fit(self, X, y):
+        try:
+            oof_proba = cross_val_predict(
+                self.estimator, 
+                X, 
+                y, 
+                cv=self.n_folds_threshold, 
+                method="predict_proba"
+            )
+        except Exception:
+            oof_proba = self.estimator.fit(X, y).predict_proba(X)
+        self.classes_ = np.sort(y.unique())
+        n_classes = len(self.classes_)
+        best_f1 = -1
+        best_w1 = 1.0
+        best_w0 = 1.0
+        weights_range = np.linspace(0.1, 10.0, 100)
+        if n_classes == 2:
+            for w1 in weights_range:
+                p1 = oof_proba[:, 1] * w1
+                p0 = oof_proba[:, 0] * 1.0 # Keep base weight for class 0 as 1
+                pred_labels = np.argmax(np.column_stack([p0, p1]), axis=1)
+                pred_y = self.classes_[pred_labels]
+                try:
+                    current_f1 = f1_score(y, pred_y, average='weighted', zero_division=0)
+                except Exception:
+                    current_f1 = 0
+                if current_f1 > best_f1:
+                    best_f1 = current_f1
+                    best_w1 = w1
+                    best_w0 = 1.0
+        else:
+            best_w1 = 1.0
+            best_w0 = 1.0
+        self.weights_ = np.array([best_w0, best_w1])
+        self.estimator.fit(X, y)
+        return self
+    def predict_proba(self, X):
+        proba = self.estimator.predict_proba(X)
+        est_classes = self.estimator.classes_
+        weight_map = {cls: w for cls, w in zip(self.classes_, self.weights_)}
+        ordered_weights = np.array([weight_map[cls] for cls in est_classes])
+        weighted_proba = proba * ordered_weights
+        row_sums = weighted_proba.sum(axis=1, keepdims=True)
+        row_sums[row_sums == 0] = 1
+        weighted_proba = weighted_proba / row_sums
+        return weighted_proba
+    def predict(self, X):
+        proba = self.predict_proba(X)
+        classes = self.estimator.classes_
+        return classes[np.argmax(proba, axis=1)]
+log1p_step = FunctionTransformer(func=log1p_sparse_transform, validate=False)
+scaler = StandardScaler()
+classifier = LogisticRegression(
+    C=1.0, 
+    penalty='l2', 
+    solver='lbfgs', 
+    max_iter=2000, 
+    class_weight='balanced', 
+    random_state=42
+)
+base_pipeline = Pipeline([
+    ('log1p', log1p_step),
+    ('scaler', scaler),
+    ('classifier', classifier)
+])
+model = Wrapper(estimator=base_pipeline)
 from sklearn.base import clone as _clone
 from sklearn.model_selection import StratifiedKFold as _StratifiedKFold
```

## Case 91
Requested action: `derived_features`

```diff
@@ -23,4 +23,5 @@
 splice_cols = [f'attribute_{i}' for i in range(1, 17)]
 intron_cols = [f'attribute_{i}' for i in range(17, 61)]
+exon_cols = ['attribute_1', 'attribute_2', 'attribute_15', 'attribute_16']
 def _count_nt(df, cols, nt):
     """Row-wise count of a given nucleotide across a set of columns."""
@@ -29,23 +30,27 @@
         total = total + df[c].eq(nt).astype(int)
     return total
-X['gc_splice_site'] = _count_nt(X, splice_cols, 'G') + _count_nt(X, splice_cols, 'C')
-X['gc_intron'] = _count_nt(X, intron_cols, 'G') + _count_nt(X, intron_cols, 'C')
-X['gc_ratio_splice_intron'] = (X['gc_splice_site'] + 1) / (X['gc_intron'] + 1)
-X['donor_GT'] = (X['attribute_3'].eq('G') & X['attribute_5'].eq('A')).astype(int)
-X['acceptor_AG'] = (X['attribute_11'].eq('A') & X['attribute_12'].eq('G')).astype(int)
-X['purine_splice'] = _count_nt(X, splice_cols, 'A') + _count_nt(X, splice_cols, 'G')
-X['pyrimidine_splice'] = _count_nt(X, splice_cols, 'C') + _count_nt(X, splice_cols, 'T')
-X['purine_pyrimidine_diff'] = X['purine_splice'] - X['pyrimidine_splice']
-X['gc_first8_splice'] = _count_nt(X, splice_cols[:8], 'G') + _count_nt(X, splice_cols[:8], 'C')
-X['gc_last8_splice'] = _count_nt(X, splice_cols[8:], 'G') + _count_nt(X, splice_cols[8:], 'C')
-X['splice_gc_asymmetry'] = X['gc_first8_splice'] - X['gc_last8_splice']
-X['intron_start_gc'] = _count_nt(X, intron_cols[:10], 'G') + _count_nt(X, intron_cols[:10], 'C')
-X['intron_end_gc'] = _count_nt(X, intron_cols[-10:], 'G') + _count_nt(X, intron_cols[-10:], 'C')
-X['a_count_splice'] = _count_nt(X, splice_cols, 'A')
-X['g_count_splice'] = _count_nt(X, splice_cols, 'G')
-X['ga_ratio_splice'] = (X['g_count_splice'] + 1) / (X['a_count_splice'] + 1)
-X['ambiguous_splice'] = sum(X[c].eq('ambiguous').astype(int) for c in splice_cols)
-X['ambiguous_intron'] = sum(X[c].eq('ambiguous').astype(int) for c in intron_cols)
-X['ambiguous_total'] = X['ambiguous_splice'] + X['ambiguous_intron']
+X['cytosine_splice'] = _count_nt(X, splice_cols, 'C')
+X['thymine_splice'] = _count_nt(X, splice_cols, 'T')
+X['ct_ratio_splice'] = (X['cytosine_splice'] + 1) / (X['thymine_splice'] + 1)
+X['cyt_guanine_ratio_splice'] = (X['cytosine_splice'] + 1) / (_count_nt(X, splice_cols, 'G') + 1)
+X['exon_gc'] = _count_nt(X, exon_cols, 'G') + _count_nt(X, exon_cols, 'C')
+X['exon_purine'] = _count_nt(X, exon_cols, 'A') + _count_nt(X, exon_cols, 'G')
+X['splice_cyt_fraction'] = (X['cytosine_splice'] + 1) / (X['cytosine_splice'] + _count_nt(X, splice_cols, 'G') + 1)
+X['a_minus_c_splice'] = _count_nt(X, splice_cols, 'A') - X['cytosine_splice']
+X['g_minus_t_splice'] = _count_nt(X, splice_cols, 'G') - X['thymine_splice']
+X['branch_point_a'] = _count_nt(X, intron_cols[:10], 'A')
+X['polypyrimidine_tract'] = _count_nt(X, splice_cols[8:14], 'C') + _count_nt(X, splice_cols[8:14], 'T')
+X['intron_purine'] = _count_nt(X, intron_cols, 'A') + _count_nt(X, intron_cols, 'G')
+X['intron_pyrimidine'] = _count_nt(X, intron_cols, 'C') + _count_nt(X, intron_cols, 'T')
+X['intron_a_content'] = _count_nt(X, intron_cols, 'A')
+X['intron_t_content'] = _count_nt(X, intron_cols, 'T')
+X['intron_c_content'] = _count_nt(X, intron_cols, 'C')
+X['intron_purine_ratio'] = (X['intron_purine'] + 1) / (X['intron_pyrimidine'] + 1)
+X['intron_gc_middle'] = _count_nt(X, intron_cols[10:34], 'G') + _count_nt(X, intron_cols[10:34], 'C')
+X['intron_gc_gradient'] = (_count_nt(X, intron_cols[-10:], 'G') + _count_nt(X, intron_cols[-10:], 'C')) - (_count_nt(X, intron_cols[:10], 'G') + _count_nt(X, intron_cols[:10], 'C'))
+X['strong_branch_point'] = (X['branch_point_a'] >= 5).astype(int)
+X['strong_polypyrimidine'] = (X['polypyrimidine_tract'] >= 4).astype(int)
+X['exon_gc_high'] = (X['exon_gc'] >= 3).astype(int)
+X['exon_intron_gc_contrast'] = (X['exon_gc'] * 11) - (_count_nt(X, intron_cols[:10], 'G') + _count_nt(X, intron_cols[:10], 'C'))
 numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
 categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
```

## Case 92
Requested action: `class_balancing`

```diff
@@ -9,6 +9,8 @@
 from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
 from sklearn.pipeline import Pipeline
-from sklearn.compose import ColumnTransformer  # FIXED: Correct import location from sklearn.compose
+from sklearn.compose import ColumnTransformer
 from sklearn.base import BaseEstimator, TransformerMixin
+from imblearn.over_sampling import SMOTE  # FIXED: Import from correct location
+from imblearn.pipeline import Pipeline as ImbPipeline  # FIXED: Use imblearn.pipeline for SMOTE compatibility
 RANDOM_SEED = 42
 random.seed(RANDOM_SEED)
@@ -43,10 +45,11 @@
         return X_encoded
 from sklearn.ensemble import RandomForestClassifier
-model = Pipeline(steps=[
+model = ImbPipeline(steps=[
     ('preprocessor', ColumnTransformer(transformers=[
         ('num', Pipeline(steps=[('imputer', KNNImputer(n_neighbors=5)), ('scaler', RobustScaler())]), numerical_cols),
         ('cat', TargetEncoder(), categorical_cols)
     ], remainder='passthrough')),
-    ('classifier', RandomForestClassifier(n_estimators=200, max_depth=8, min_samples_leaf=4, n_jobs=-1, random_state=RANDOM_SEED))
+    ('sampler', SMOTE(random_state=RANDOM_SEED, k_neighbors=5)),
+    ('classifier', RandomForestClassifier(n_estimators=200, max_depth=8, min_samples_leaf=4, n_jobs=-1, random_state=RANDOM_SEED, class_weight='balanced', random_state=RANDOM_SEED))
 ])
 from sklearn.base import clone as _clone
```

## Case 93
Requested action: `scaling_method`

```diff
@@ -4,5 +4,5 @@
 import json
 from sklearn.impute import KNNImputer, SimpleImputer
-from sklearn.preprocessing import RobustScaler, OneHotEncoder
+from sklearn.preprocessing import RobustScaler, OneHotEncoder, MinMaxScaler
 from sklearn.compose import ColumnTransformer
 from sklearn.pipeline import Pipeline
@@ -10,9 +10,11 @@
 from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
 from sklearn.linear_model import LogisticRegression
+from sklearn.ensemble import StackingClassifier, HistGradientBoostingClassifier, ExtraTreesClassifier
+from sklearn.svm import SVC
+from sklearn.model_selection import RandomizedSearchCV
+from scipy.stats import loguniform, randint
 RANDOM_SEED = 42
 random.seed(RANDOM_SEED)
 np.random.seed(RANDOM_SEED)
-from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
-from scipy.stats import loguniform, randint
 data = pd.read_csv('data.csv')
 data = data.dropna(subset=['class'])
@@ -39,4 +41,7 @@
 ])
 y = y.map({'c0': 0, 'c1': 1})
+from sklearn.linear_model import LogisticRegression
+from sklearn.ensemble import StackingClassifier, HistGradientBoostingClassifier, ExtraTreesClassifier
+from sklearn.svm import SVC
 from sklearn.linear_model import LogisticRegression
 from sklearn.ensemble import StackingClassifier, HistGradientBoostingClassifier, ExtraTreesClassifier
```

## Case 94
Requested action: `derived_features`

```diff
@@ -3,9 +3,12 @@
 import numpy as np
 import json
-from sklearn.impute import KNNImputer, SimpleImputer
+from sklearn.impute import SimpleImputer
 from sklearn.preprocessing import StandardScaler, OneHotEncoder
 from sklearn.compose import ColumnTransformer
 from sklearn.pipeline import Pipeline
 from sklearn.linear_model import LogisticRegression
+from sklearn.preprocessing import LabelEncoder
+from imblearn.over_sampling import SMOTE
+from imblearn.pipeline import Pipeline as ImblearnPipeline
 RANDOM_SEED = 42
 random.seed(RANDOM_SEED)
@@ -18,23 +21,54 @@
 if 'Latitude' in X.columns:
     X['Latitude'] = pd.to_numeric(X['Latitude'].astype(str).str.replace('_', ''), errors='coerce')
-num_cols = X.select_dtypes(include=['number']).columns.tolist()
-cat_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
-if num_cols:
-    knn_imputer = KNNImputer(n_neighbors=5)
-    X[num_cols] = knn_imputer.fit_transform(X[num_cols])
-if cat_cols:
-    cat_imputer = SimpleImputer(strategy='most_frequent')
-    X[cat_cols] = cat_imputer.fit_transform(X[cat_cols])
-if cat_cols:
-    encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
-    encoded = encoder.fit_transform(X[cat_cols])
-    encoded_df = pd.DataFrame(encoded, columns=encoder.get_feature_names_out(cat_cols))
-    X = pd.concat([X.drop(columns=cat_cols), encoded_df], axis=1)
-    cat_cols = encoded_df.columns.tolist()
-if num_cols:
+X['Ht_to_DBH_Ratio'] = X['Ht'] / (X['DBH'] + 1e-6)
+X['Crown_Brnch_Product'] = X['Crown_Fm'] * X['Brnch_Fm']
+X['Frost_Altitude_Score'] = X['Frosts'] * (X['Altitude'].div(X['Altitude'].max(), axis=0).fillna(0))
+X['Surv_Vig_Index'] = X['Surv'] / (X['Vig'] + 1e-6)
+HIGH_ALTITUDE_THRESHOLD = 1000  # Example known threshold from domain knowledge
+X['High_Altitude'] = (X['Altitude'] > HIGH_ALTITUDE_THRESHOLD).astype(int)
+LOW_RAINFALL_THRESHOLD = 600  # Example known threshold
+X['Low_Rainfall'] = (X['Rainfall'] < LOW_RAINFALL_THRESHOLD).astype(int)
+LATER_YEAR_THRESHOLD = 2000  # Example known threshold
+X['Later_Year'] = (X['Year'] >= LATER_YEAR_THRESHOLD).astype(int)
+X['Latitude_Band'] = (X['Latitude'] // 10).astype(int)
+X_array = X.values
+imputer = SimpleImputer(strategy='median')
+X_imputed = imputer.fit_transform(X_array)
+X = pd.DataFrame(X_imputed, columns=X.columns)
+assert X.isnull().sum().sum() == 0, "NaN values remain after imputation"
+categorical_features = ['Locality', 'Sp']
+if all(col in X.columns for col in categorical_features):
+    preprocessor = ColumnTransformer(
+        transformers=[
+            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features)
+        ],
+        remainder='passthrough'  # other columns pass through
+    )
+    X_processed = preprocessor.fit_transform(X)
+    if hasattr(preprocessor, 'named_transformers_'):
+        cat_transformer = preprocessor.named_transformers_['cat']
+        cat_feature_names = cat_transformer.get_feature_names_out(categorical_features)
+        numeric_features = [col for col in X.columns if col not in categorical_features]
+        feature_names = np.concatenate([numeric_features, cat_feature_names])
+else:
+    X_processed = X.values
+    feature_names = X.columns.tolist()
+numeric_mask = np.ones(X_processed.shape[1], dtype=bool)
+if 'preprocessor' in locals():
+    cat_dim = len(cat_feature_names) if 'cat_feature_names' in locals() else 0
+    numeric_mask[:len(X.columns) - cat_dim] = True
+    numeric_mask[len(X.columns) - cat_dim:] = False
+if numeric_mask.any():
     scaler = StandardScaler()
-    X[num_cols] = scaler.fit_transform(X[num_cols])
-from sklearn.linear_model import LogisticRegression
-model = LogisticRegression(max_iter=1000, multi_class='multinomial', solver='lbfgs', C=1.0, random_state=42)
+    X_scaled = X_processed.copy()
+    X_scaled[:, numeric_mask] = scaler.fit_transform(X_processed[:, numeric_mask])
+else:
+    X_scaled = X_processed
+X_processed = pd.DataFrame(X_scaled, columns=feature_names)
+model_pipeline = ImblearnPipeline([
+    ('smote', SMOTE(random_state=RANDOM_SEED)),
+    ('classifier', LogisticRegression(max_iter=1000, multi_class='multinomial', solver='lbfgs', C=1.0, random_state=RANDOM_SEED))
+])
+model = model_pipeline
 from sklearn.base import clone as _clone
 from sklearn.model_selection import StratifiedKFold as _StratifiedKFold
```

## Case 95
Requested action: `derived_features`

```diff
@@ -19,4 +19,18 @@
 le = LabelEncoder()
 y = pd.Series(le.fit_transform(y), index=y.index, name='Class')
+X = X.drop(columns=['StudyID', 'Age.3.categories'], errors='ignore')
+X = X.drop(columns=['V4', 'V19', 'V20', 'V21', 'V24', 'V25', 'V26', 'V29', 'V32', 'V40'], errors='ignore')
+X['lipophilicity_size_product'] = X['V12'] * X['V8']
+X['functional_group_density'] = X['V5'] / (X['V8'] + 1)
+X['polarity_lipophilicity_ratio'] = X['V2'] / (np.abs(X['V12']) + 0.1)
+X['molecular_compactness'] = X['V15'] / (X['V8'] + 1)
+X['size_ratio_v39_v15'] = X['V39'] / (X['V15'] + 0.1)
+X['ring_complexity_interaction'] = X['V7'] * X['V16']
+X['hbond_lipophilicity_ratio'] = X['V14'] / (np.abs(X['V12']) + 0.1)
+X['is_large_molecule'] = (X['V8'] > 50).astype(int)
+X['is_lipophilic'] = (X['V12'] > 1).astype(int)
+X['size_diff_v39_v15'] = X['V39'] - X['V15']
+X['structural_density'] = (X['V7'] + X['V9'] + X['V10']) / (X['V8'] + 1)
+X['v37_v13_ratio'] = X['V37'] / (X['V13'] + 0.1)
 numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
 categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
```

## Case 96
Requested action: `class_balancing`

```diff
@@ -4,9 +4,12 @@
 import json
 from sklearn.model_selection import StratifiedKFold
-from sklearn.impute import KNNImputer, SimpleImputer
+from sklearn.impute import SimpleImputer
 from sklearn.compose import ColumnTransformer
 from sklearn.preprocessing import OneHotEncoder, RobustScaler
 from sklearn.linear_model import LogisticRegression
 from sklearn.pipeline import Pipeline
+from imblearn.over_sampling import SMOTE
+from imblearn.under_sampling import RandomUnderSampler
+from imblearn.pipeline import Pipeline as ImbPipeline
 RANDOM_SEED = 42
 random.seed(RANDOM_SEED)
@@ -17,20 +20,22 @@
 numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
 categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
-if numerical_cols:
-    knn_imputer = KNNImputer(n_neighbors=5)
-    X[numerical_cols] = knn_imputer.fit_transform(X[numerical_cols])
-if categorical_cols:
-    simple_imputer = SimpleImputer(strategy='most_frequent')
-    X[categorical_cols] = simple_imputer.fit_transform(X[categorical_cols])
 y_binary = y.map({'c0': 0, 'c1': 1})
 preprocessor = ColumnTransformer(
     transformers=[
         ('num', RobustScaler(), numerical_cols),
-        ('cat', OneHotEncoder(drop='first', handle_unknown='ignore', max_categories=10), categorical_cols)
+        ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), categorical_cols)
     ],
     remainder='passthrough'
 )
-model = Pipeline(steps=[
-    ('preprocessor', preprocessor),
+pass
+model = ImbPipeline(steps=[
+    ('preprocessor', ColumnTransformer(
+        transformers=[
+            ('num', RobustScaler(), numerical_cols),
+            ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), categorical_cols)
+        ],
+        remainder='passthrough'
+    )),
+    ('sampler', SMOTE(k_neighbors=5, random_state=RANDOM_SEED)),
     ('classifier', LogisticRegression(max_iter=1000, class_weight='balanced', solver='lbfgs'))
 ])
```

## Case 97
Requested action: `scaling_method`

```diff
@@ -6,5 +6,5 @@
 import json
 from sklearn.linear_model import LogisticRegression
-from sklearn.preprocessing import RobustScaler, PowerTransformer, LabelEncoder, OneHotEncoder
+from sklearn.preprocessing import PowerTransformer, LabelEncoder, OneHotEncoder, StandardScaler
 from sklearn.pipeline import Pipeline
 from sklearn.impute import SimpleImputer
@@ -22,5 +22,5 @@
 categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
 from sklearn.linear_model import LogisticRegression
-from sklearn.preprocessing import RobustScaler, PowerTransformer, LabelEncoder, OneHotEncoder
+from sklearn.preprocessing import PowerTransformer, LabelEncoder, OneHotEncoder, StandardScaler
 from sklearn.pipeline import Pipeline
 from sklearn.impute import SimpleImputer
@@ -30,6 +30,5 @@
         ('num', Pipeline([
             ('imputer', SimpleImputer(strategy='median')),
-            ('power_transformer', PowerTransformer(method='yeo-johnson', standardize=True)),
-            ('scaler', RobustScaler())
+            ('power_transformer', PowerTransformer(method='yeo-johnson', standardize=True))
         ]), numerical_cols),
         ('cat', Pipeline([
```

## Case 98
Requested action: `ensemble`

```diff

```

## Case 99
Requested action: `ALGORITHM_SELECTION`

```diff
@@ -28,11 +28,6 @@
 print(f"Feature names: {numerical_cols}")
 assert len(y_encoded) == len(data), "Target encoding mismatch!"
-from sklearn.linear_model import LogisticRegression
-base = Pipeline([('scaler', StandardScaler()), ('classifier', LogisticRegression(multi_class='multinomial', penalty='l2', solver='lbfgs', random_state=42))])
-param_dist = {
-    'classifier__C': loguniform(1e-3, 1e3),
-    'classifier__max_iter': randint(100, 10000)
-}
-model = RandomizedSearchCV(base, param_distributions=param_dist, n_iter=20, cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42), scoring='accuracy', random_state=42, n_jobs=1, refit=True)
+from sklearn.ensemble import RandomForestClassifier
+model = RandomForestClassifier(n_estimators=100, max_depth=None, random_state=42)
 from sklearn.base import clone as _clone
 from sklearn.model_selection import StratifiedKFold as _StratifiedKFold
```

