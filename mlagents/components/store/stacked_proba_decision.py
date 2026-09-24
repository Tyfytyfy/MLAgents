# component: {"name": "stacked_proba_decision", "field": "decision", "class_name": "StackedProbaDecision", "description": "Wraps the base pipeline, trains it via internal K-fold to get out-of-fold class probabilities, then fits a small logistic-regression meta-model on those OOF probabilities to correct systematic mislabeling between classes 1 and 2 (ranking is good, AUC 0.95, but raw argmax mislabels ~1/3 of classes 1/2 - a learned recalibration of the probability simplex can fix this better than fixed per-class weights/thresholds)."}

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression


class StackedProbaDecision(BaseEstimator):
    def __init__(self, estimator=None, n_splits=5, random_state=42):
        self.estimator = estimator
        self.n_splits = n_splits
        self.random_state = random_state

    def fit(self, X, y):
        X = X.reset_index(drop=True) if hasattr(X, "reset_index") else pd.DataFrame(X)
        y = pd.Series(np.asarray(y)).reset_index(drop=True)

        skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        classes = np.unique(y)
        oof_proba = np.zeros((len(y), len(classes)))

        for tr_idx, te_idx in skf.split(X, y):
            est = clone(self.estimator)
            X_tr = X.iloc[tr_idx] if hasattr(X, "iloc") else X[tr_idx]
            X_te = X.iloc[te_idx] if hasattr(X, "iloc") else X[te_idx]
            y_tr = y.iloc[tr_idx]
            est.fit(X_tr, y_tr)
            oof_proba[te_idx] = est.predict_proba(X_te)

        self.meta_ = LogisticRegression(max_iter=2000, C=1.0)
        self.meta_.fit(oof_proba, y)

        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X, y)
        self.classes_ = self.estimator_.classes_
        return self

    def predict_proba(self, X):
        base_proba = self.estimator_.predict_proba(X)
        return self.meta_.predict_proba(base_proba)

    def predict(self, X):
        base_proba = self.estimator_.predict_proba(X)
        return self.meta_.predict(base_proba)
