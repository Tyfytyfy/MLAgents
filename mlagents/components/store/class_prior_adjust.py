# component: {"name": "class_prior_adjust", "field": "decision", "class_name": "ClassPriorAdjust", "description": "test"}

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import StratifiedKFold, cross_val_predict


class ClassPriorAdjust(BaseEstimator, ClassifierMixin):
    """argmax(p(x) * w) with w tuned on out-of-fold probabilities of the training data.

    Coordinate ascent on log-weights; the fold used to tune w never overlaps the rows
    the wrapped estimator is finally fitted on only through the OOF construction, so no
    row scores itself.
    """

    def __init__(self, estimator=None, inner_splits=3, grid=(0.5, 0.7, 0.85, 1.0, 1.2, 1.5, 2.0),
                 rounds=2, random_state=42):
        self.estimator = estimator
        self.inner_splits = inner_splits
        self.grid = grid
        self.rounds = rounds
        self.random_state = random_state

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        cv = StratifiedKFold(n_splits=self.inner_splits, shuffle=True, random_state=self.random_state)
        oof = cross_val_predict(clone(self.estimator), X, y, cv=cv, method="predict_proba")
        w = np.ones(len(self.classes_))
        best = (oof.argmax(1) == np.searchsorted(self.classes_, y)).mean()
        target = np.searchsorted(self.classes_, y)
        for _ in range(self.rounds):
            for k in range(len(w)):
                for g in self.grid:
                    trial = w.copy(); trial[k] = g
                    acc = ((oof * trial).argmax(1) == target).mean()
                    if acc > best + 1e-9:
                        best, w = acc, trial
        self.weights_ = w
        self.estimator_ = clone(self.estimator).fit(X, y)
        return self

    def predict_proba(self, X):
        p = self.estimator_.predict_proba(X) * self.weights_
        return p / p.sum(1, keepdims=True)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]
