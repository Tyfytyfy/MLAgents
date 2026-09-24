# component: {"name": "ambiguous_pair_resolver", "field": "decision", "class_name": "AmbiguousPairResolver", "description": "Wraps the base pipeline; when the top-2 predicted classes for a sample are exactly the persistently confused pair (classes 1 and 2, the two most-confused vehicle silhouette classes), a dedicated secondary logistic-regression classifier trained only on those two classes' training rows resolves the tie instead of the base model's argmax."}

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


class AmbiguousPairResolver(BaseEstimator, ClassifierMixin):
    def __init__(self, estimator=None, class_a=1, class_b=2):
        self.estimator = estimator
        self.class_a = class_a
        self.class_b = class_b

    def fit(self, X, y):
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X, y)

        y_arr = np.asarray(y)
        mask = np.isin(y_arr, [self.class_a, self.class_b])

        if hasattr(X, 'iloc'):
            X_sub = X.iloc[mask]
        else:
            X_sub = X[mask]
        y_sub = y_arr[mask]

        self.secondary_ = Pipeline([
            ('scaler', StandardScaler()),
            ('clf', LogisticRegression(max_iter=2000, class_weight='balanced',
                                        C=1.0, random_state=42)),
        ])

        if len(np.unique(y_sub)) >= 2:
            self.secondary_.fit(X_sub, y_sub)
            self.has_secondary_ = True
        else:
            self.has_secondary_ = False

        self.classes_ = self.estimator_.classes_
        return self

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

    def predict(self, X):
        proba = self.estimator_.predict_proba(X)
        classes = np.asarray(self.estimator_.classes_)
        order = np.argsort(-proba, axis=1)
        top1 = classes[order[:, 0]]
        top2 = classes[order[:, 1]]
        preds = top1.copy()

        ambig = np.isin(top1, [self.class_a, self.class_b]) & np.isin(top2, [self.class_a, self.class_b])

        if ambig.any() and getattr(self, 'has_secondary_', False):
            if hasattr(X, 'iloc'):
                X_amb = X.iloc[ambig]
            else:
                X_amb = X[ambig]
            sec_pred = self.secondary_.predict(X_amb)
            preds[ambig] = sec_pred

        return preds
