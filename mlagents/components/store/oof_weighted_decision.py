# component: {"name": "oof_weighted_decision", "field": "decision", "class_name": "OOFWeightedDecision", "description": "Wraps the pipeline: tunes per-class probability multipliers on out-of-fold predictions of the training fold (via internal StratifiedKFold) to correct the systematic 1<->2 confusion where ranking (AUC) is much better than the argmax labelling, then applies argmax(proba*weights) at predict time."}

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score

class OOFWeightedDecision(BaseEstimator, ClassifierMixin):
    def __init__(self, estimator=None):
        self.estimator = estimator

    def fit(self, X, y):
        estimator = self.estimator
        y = np.asarray(y)
        classes = np.unique(y)
        n_classes = len(classes)

        if hasattr(X, "iloc"):
            X_ = X.reset_index(drop=True)
        else:
            X_ = X

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        oof_proba = np.zeros((len(y), n_classes))
        for tr_idx, te_idx in cv.split(X_, y):
            if hasattr(X_, "iloc"):
                X_tr, X_te = X_.iloc[tr_idx], X_.iloc[te_idx]
            else:
                X_tr, X_te = X_[tr_idx], X_[te_idx]
            est = clone(estimator)
            est.fit(X_tr, y[tr_idx])
            proba = est.predict_proba(X_te)
            for j, c in enumerate(est.classes_):
                col = np.where(classes == c)[0][0]
                oof_proba[te_idx, col] = proba[:, j]

        best_w = np.ones(n_classes)
        best_acc = accuracy_score(y, classes[np.argmax(oof_proba, axis=1)])
        grid = [0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4]
        for c_idx in range(n_classes):
            best_local = 1.0
            local_best_acc = best_acc
            for w in grid:
                weights = np.ones(n_classes)
                weights[c_idx] = w
                pred = classes[np.argmax(oof_proba * weights, axis=1)]
                acc = accuracy_score(y, pred)
                if acc > local_best_acc:
                    local_best_acc = acc
                    best_local = w
            best_w[c_idx] = best_local
            if local_best_acc > best_acc:
                best_acc = local_best_acc

        self.weights_ = best_w
        self.classes_ = classes
        self.estimator_ = clone(estimator)
        self.estimator_.fit(X, y)
        return self

    def predict_proba(self, X):
        proba = self.estimator_.predict_proba(X)
        aligned = np.zeros((proba.shape[0], len(self.classes_)))
        for j, c in enumerate(self.estimator_.classes_):
            col = np.where(self.classes_ == c)[0][0]
            aligned[:, col] = proba[:, j]
        return aligned

    def predict(self, X):
        proba = self.predict_proba(X) * self.weights_
        return self.classes_[np.argmax(proba, axis=1)]
