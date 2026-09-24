# component: {"name": "proba_weighted_decision", "field": "decision", "class_name": "ProbaWeightedDecision", "description": "Rescales predict_proba per-class using weights tuned on internal out-of-fold CV to fix the accuracy-vs-AUC gap caused by classes 1/2 confusion."}

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score

class ProbaWeightedDecision(BaseEstimator, ClassifierMixin):
    """Wraps a probabilistic classifier and rescales predict_proba columns by
    per-class weights tuned via internal out-of-fold cross-validation to
    maximize accuracy. Useful when ROC-AUC >> accuracy (good ranking, bad
    argmax cut), as observed here between classes 1 and 2."""

    def __init__(self, estimator=None, cv=5, random_state=42):
        self.estimator = estimator
        self.cv = cv
        self.random_state = random_state

    def fit(self, X, y):
        y_arr = np.asarray(y)
        self.classes_ = np.unique(y_arr)
        n_classes = len(self.classes_)

        skf = StratifiedKFold(n_splits=self.cv, shuffle=True, random_state=self.random_state)
        oof_proba = np.zeros((len(y_arr), n_classes))
        for tr, te in skf.split(X, y_arr):
            X_tr = X.iloc[tr] if hasattr(X, "iloc") else X[tr]
            X_te = X.iloc[te] if hasattr(X, "iloc") else X[te]
            est = clone(self.estimator)
            est.fit(X_tr, y_arr[tr])
            proba = est.predict_proba(X_te)
            # align columns to self.classes_ ordering
            for ci, cls in enumerate(est.classes_):
                col = np.where(self.classes_ == cls)[0][0]
                oof_proba[te, col] = proba[:, ci]

        w = np.ones(n_classes)
        grid = np.arange(0.5, 2.01, 0.1)
        best_acc = accuracy_score(y_arr, self.classes_[np.argmax(oof_proba * w, axis=1)])
        for _ in range(3):
            improved = False
            for ci in range(n_classes):
                best_local = w[ci]
                best_local_acc = best_acc
                for g in grid:
                    w_try = w.copy()
                    w_try[ci] = g
                    pred = self.classes_[np.argmax(oof_proba * w_try, axis=1)]
                    acc = accuracy_score(y_arr, pred)
                    if acc > best_local_acc + 1e-9:
                        best_local_acc = acc
                        best_local = g
                        improved = True
                w[ci] = best_local
                best_acc = best_local_acc
            if not improved:
                break
        self.weights_ = w

        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X, y_arr)
        return self

    def predict_proba(self, X):
        proba = self.estimator_.predict_proba(X)
        out = np.zeros_like(proba)
        for ci, cls in enumerate(self.estimator_.classes_):
            col = np.where(self.classes_ == cls)[0][0]
            out[:, col] = proba[:, ci]
        return out * self.weights_

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]
