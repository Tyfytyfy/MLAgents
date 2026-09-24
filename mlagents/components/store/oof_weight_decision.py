# component: {"name": "oof_weight_decision", "field": "decision", "class_name": "OofWeightDecision", "description": ""}
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import StratifiedKFold, cross_val_predict


class OofWeightDecision(BaseEstimator, ClassifierMixin):
    """Wraps a probabilistic estimator and learns per-class multiplicative
    weights on out-of-fold probabilities of the training data, then applies
    argmax(proba * weight) at predict time. Useful when ROC-AUC is much
    higher than accuracy (good ranking, bad default cut), which is exactly
    the situation on this dataset: classes 1 and 2 are heavily confused
    with each other even though the model separates them well in probability
    space, so tilting the decision boundary between just those classes
    (rather than retraining a new model) should recover accuracy."""

    def __init__(self, estimator=None, cv=5, n_rounds=3):
        self.estimator = estimator
        self.cv = cv
        self.n_rounds = n_rounds

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        n_classes = len(self.classes_)
        base = self.estimator if self.estimator is not None else None
        skf = StratifiedKFold(n_splits=self.cv, shuffle=True, random_state=42)
        oof_proba = cross_val_predict(clone(base), X, y, cv=skf, method="predict_proba")

        # map labels to 0..n-1 positions matching columns of predict_proba
        label_to_idx = {c: i for i, c in enumerate(self.classes_)}
        y_idx = np.array([label_to_idx[v] for v in y])

        weights = np.ones(n_classes)
        candidates = np.linspace(0.5, 1.8, 14)

        def score(w):
            pred_idx = np.argmax(oof_proba * w[None, :], axis=1)
            return np.mean(pred_idx == y_idx)

        best_score = score(weights)
        for _ in range(self.n_rounds):
            improved = False
            for j in range(n_classes):
                best_w_j = weights[j]
                for cand in candidates:
                    trial = weights.copy()
                    trial[j] = cand
                    s = score(trial)
                    if s > best_score:
                        best_score = s
                        best_w_j = cand
                        improved = True
                weights[j] = best_w_j
            if not improved:
                break

        self.weights_ = weights
        self.estimator_ = clone(base)
        self.estimator_.fit(X, y)
        return self

    def predict_proba(self, X):
        proba = self.estimator_.predict_proba(X)
        weighted = proba * self.weights_[None, :]
        weighted = weighted / weighted.sum(axis=1, keepdims=True)
        return weighted

    def predict(self, X):
        weighted = self.estimator_.predict_proba(X) * self.weights_[None, :]
        idx = np.argmax(weighted, axis=1)
        return self.classes_[idx]
