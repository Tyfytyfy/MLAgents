# component: {"name": "weighted_proba_decision", "field": "decision", "class_name": "WeightedProbaDecision", "description": "Wraps an estimator; tunes per-class probability multipliers for the most-confused class pair (1 vs 2) on out-of-fold predictions of the training fold, then uses weighted argmax at predict time while leaving predict_proba (used for ROC-AUC) unchanged - addresses the gap between high ROC-AUC (0.94) and lower accuracy (0.79) caused by classes 1/2 overlapping in probability space."}
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import StratifiedKFold, cross_val_predict


class WeightedProbaDecision(BaseEstimator, ClassifierMixin):
    def __init__(self, estimator=None, cv=5, random_state=42):
        self.estimator = estimator
        self.cv = cv
        self.random_state = random_state

    def fit(self, X, y):
        y_arr = np.asarray(y)
        self.classes_ = np.unique(y_arr)
        n_classes = len(self.classes_)

        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X, y)

        skf = StratifiedKFold(n_splits=self.cv, shuffle=True, random_state=self.random_state)
        try:
            oof_proba = cross_val_predict(clone(self.estimator), X, y_arr, cv=skf, method='predict_proba')
        except Exception:
            self.weights_ = np.ones(n_classes)
            return self

        best_w = np.ones(n_classes)
        best_acc = (oof_proba.argmax(axis=1) == y_arr).mean()

        if n_classes > 2:
            # tune weights for the two most-confused classes (highest off-diagonal confusion)
            pred0 = oof_proba.argmax(axis=1)
            conf = np.zeros((n_classes, n_classes))
            for t, p in zip(y_arr, pred0):
                if t != p:
                    conf[t, p] += 1
            i, j = np.unravel_index(np.argmax(conf + conf.T), conf.shape)
        else:
            i, j = 0, 1

        grid = np.arange(0.6, 1.45, 0.05)
        for wi in grid:
            for wj in grid:
                w = np.ones(n_classes)
                w[i] = wi
                w[j] = wj
                pred = (oof_proba * w).argmax(axis=1)
                acc = (pred == y_arr).mean()
                if acc > best_acc:
                    best_acc = acc
                    best_w = w.copy()

        self.weights_ = best_w
        return self

    def predict(self, X):
        proba = self.estimator_.predict_proba(X)
        weighted = proba * self.weights_
        idx = weighted.argmax(axis=1)
        return self.classes_[idx]

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)
