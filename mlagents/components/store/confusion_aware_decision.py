# component: {"name": "confusion_aware_decision", "field": "decision", "class_name": "ConfusionAwareDecision", "description": ""}

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import StratifiedKFold

class ConfusionAwareDecision(BaseEstimator, ClassifierMixin):
    """Wraps a probabilistic classifier and learns per-class multiplicative weights
    on out-of-fold probabilities (from an internal CV split of the training fold) to
    correct systematic argmax confusions (e.g. class 1 <-> class 7 on this dataset),
    where ROC-AUC is much higher than accuracy - a sign that probabilities rank well
    but the raw argmax cutoff is biased between specific class pairs."""

    def __init__(self, estimator=None, n_splits=5, random_state=42):
        self.estimator = estimator
        self.n_splits = n_splits
        self.random_state = random_state

    def _acc(self, proba, w, y_arr):
        pred = self.classes_[np.argmax(proba * w, axis=1)]
        return (pred == y_arr).mean()

    def fit(self, X, y):
        y_arr = np.asarray(y)
        self.classes_ = np.unique(y_arr)
        n_classes = len(self.classes_)
        skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        oof_proba = np.zeros((len(y_arr), n_classes))
        for tr, te in skf.split(X, y_arr):
            est = clone(self.estimator)
            X_tr = X.iloc[tr] if hasattr(X, "iloc") else X[tr]
            X_te = X.iloc[te] if hasattr(X, "iloc") else X[te]
            est.fit(X_tr, y_arr[tr])
            oof_proba[te] = est.predict_proba(X_te)

        w = np.ones(n_classes)
        best_acc = self._acc(oof_proba, w, y_arr)
        for _ in range(3):
            improved = False
            for i in range(n_classes):
                best_wi = w[i]
                for cand in np.linspace(0.5, 1.5, 21):
                    w2 = w.copy()
                    w2[i] = cand
                    acc = self._acc(oof_proba, w2, y_arr)
                    if acc > best_acc + 1e-12:
                        best_acc = acc
                        best_wi = cand
                        improved = True
                w[i] = best_wi
            if not improved:
                break
        self.weights_ = w
        self.estimator_ = clone(self.estimator).fit(X, y_arr)
        return self

    def predict_proba(self, X):
        proba = self.estimator_.predict_proba(X)
        return proba * self.weights_

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]
