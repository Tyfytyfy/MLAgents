# component: {"name": "proba_weight_decision", "field": "decision", "class_name": "ProbaWeightDecision", "description": "Learns per-class multiplicative weights on out-of-fold probabilities (via internal StratifiedKFold on the training fold) to correct the argmax decision boundary where ROC-AUC is much higher than accuracy, i.e. ranking is good but 0.5 cut mislabels overlapping classes."}

import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.model_selection import StratifiedKFold


class ProbaWeightDecision(BaseEstimator):
    """Wraps a probabilistic estimator and learns per-class multiplicative
    weights on out-of-fold probabilities of the training data, then applies
    them at predict time (argmax of weighted proba) instead of the raw
    argmax. Useful when ROC-AUC is much higher than accuracy: the model
    ranks classes well but the default 0.5/argmax cut mislabels because of
    class overlap (e.g. classes 1 and 2 here are heavily confused)."""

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
            # align columns to self.classes_ order (est.classes_ may differ in order)
            col_idx = np.searchsorted(self.classes_, est.classes_)
            aligned = np.zeros((proba.shape[0], n_classes))
            aligned[:, col_idx] = proba
            oof_proba[te] = aligned

        weights = np.ones(n_classes)

        def acc_for(w):
            idx = (oof_proba * w).argmax(axis=1)
            preds = self.classes_[idx]
            return (preds == y_arr).mean()

        best_acc = acc_for(weights)
        grid = np.linspace(0.4, 2.2, 19)
        # coordinate ascent, a couple of passes
        for _ in range(3):
            improved = False
            for i in range(n_classes):
                best_w = weights[i]
                local_best = best_acc
                for w in grid:
                    weights[i] = w
                    a = acc_for(weights)
                    if a > local_best:
                        local_best = a
                        best_w = w
                weights[i] = best_w
                if local_best > best_acc:
                    best_acc = local_best
                    improved = True
            if not improved:
                break

        self.weights_ = weights
        self.estimator_ = clone(self.estimator).fit(X, y_arr)
        return self

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

    def predict(self, X):
        proba = self.estimator_.predict_proba(X)
        col_idx = np.searchsorted(self.classes_, self.estimator_.classes_)
        aligned = np.zeros((proba.shape[0], len(self.classes_)))
        aligned[:, col_idx] = proba
        idx = (aligned * self.weights_).argmax(axis=1)
        return self.classes_[idx]
