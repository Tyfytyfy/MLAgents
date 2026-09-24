# component: {"name": "class_weighted_decision", "field": "decision", "class_name": "ClassWeightedDecision", "description": "Wraps the fitted pipeline; using internal CV out-of-fold probabilities on the training fold it searches per-class multiplicative weights (coordinate search) to correct the systematic 1<->2 confusion where ranking (AUC 0.95) is much better than argmax labelling (acc 0.81)."}

import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import accuracy_score


class ClassWeightedDecision(BaseEstimator):
    def __init__(self, estimator=None, cv=5, random_state=42):
        self.estimator = estimator
        self.cv = cv
        self.random_state = random_state

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        n_classes = len(self.classes_)
        class_to_idx = {c: i for i, c in enumerate(self.classes_)}
        y_idx = np.array([class_to_idx[v] for v in y])

        est = clone(self.estimator)
        proba_oof = cross_val_predict(est, X, y, cv=self.cv, method='predict_proba')

        weights = np.ones(n_classes)
        grid = np.arange(0.5, 1.55, 0.05)

        def acc_for(w):
            pred_idx = np.argmax(proba_oof * w, axis=1)
            return accuracy_score(y_idx, pred_idx)

        best_acc = acc_for(weights)
        improved = True
        n_rounds = 0
        while improved and n_rounds < 3:
            improved = False
            n_rounds += 1
            for i in range(n_classes):
                best_w_i = weights[i]
                for w in grid:
                    trial = weights.copy()
                    trial[i] = w
                    a = acc_for(trial)
                    if a > best_acc:
                        best_acc = a
                        best_w_i = w
                        improved = True
                weights[i] = best_w_i

        self.weights_ = weights
        self.estimator_ = clone(self.estimator).fit(X, y)
        return self

    def predict_proba(self, X):
        proba = self.estimator_.predict_proba(X)
        w = self.weights_
        adj = proba * w
        s = adj.sum(axis=1, keepdims=True)
        s[s == 0] = 1.0
        return adj / s

    def predict(self, X):
        proba = self.estimator_.predict_proba(X)
        adj = proba * self.weights_
        idx = np.argmax(adj, axis=1)
        return self.classes_[idx]
