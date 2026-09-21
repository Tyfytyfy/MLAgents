# component: {"name": "class_weight_threshold", "field": "decision", "class_name": "ClassWeightThreshold", "description": ""}
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score

class ClassWeightThreshold(BaseEstimator, ClassifierMixin):
    """Wraps a probabilistic estimator and learns per-class multiplicative
    weights on out-of-fold probabilities of the training data, then applies
    them at predict time before taking argmax. This corrects the gap between
    high ROC-AUC (good ranking) and lower accuracy (bad cut points) seen on
    this dataset by re-biasing decision boundaries toward under-recalled
    classes (here classes 0, 3, 4) without touching the underlying model."""

    def __init__(self, estimator=None):
        self.estimator = estimator

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        n_classes = len(self.classes_)

        # out-of-fold probabilities on training data to tune weights honestly
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        oof_proba = np.zeros((len(y), n_classes))
        if hasattr(X, "iloc"):
            X_reset = X.reset_index(drop=True)
        else:
            X_reset = X
        y_reset = y

        for tr_idx, te_idx in cv.split(X_reset, y_reset):
            X_tr = X_reset.iloc[tr_idx] if hasattr(X_reset, "iloc") else X_reset[tr_idx]
            X_te = X_reset.iloc[te_idx] if hasattr(X_reset, "iloc") else X_reset[te_idx]
            y_tr = y_reset[tr_idx]
            est = clone(self.estimator)
            est.fit(X_tr, y_tr)
            proba = est.predict_proba(X_te)
            # map columns to full class set (some folds may miss a class after resampling logic upstream)
            for j, c in enumerate(est.classes_):
                col = np.where(self.classes_ == c)[0][0]
                oof_proba[te_idx, col] = proba[:, j]

        # coordinate ascent on per-class weights to maximize accuracy
        weights = np.ones(n_classes)
        best_acc = accuracy_score(y_reset, self.classes_[np.argmax(oof_proba, axis=1)])
        candidates = [0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.7, 2.0]
        improved = True
        n_rounds = 0
        while improved and n_rounds < 3:
            improved = False
            n_rounds += 1
            for k in range(n_classes):
                best_w = weights[k]
                for w in candidates:
                    trial = weights.copy()
                    trial[k] = w
                    pred = self.classes_[np.argmax(oof_proba * trial, axis=1)]
                    acc = accuracy_score(y_reset, pred)
                    if acc > best_acc:
                        best_acc = acc
                        best_w = w
                        improved = True
                weights[k] = best_w

        self.weights_ = weights
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X, y)
        return self

    def predict_proba(self, X):
        proba = self.estimator_.predict_proba(X)
        # align columns
        full = np.zeros((proba.shape[0], len(self.classes_)))
        for j, c in enumerate(self.estimator_.classes_):
            col = np.where(self.classes_ == c)[0][0]
            full[:, col] = proba[:, j]
        return full

    def predict(self, X):
        proba = self.predict_proba(X)
        weighted = proba * self.weights_
        return self.classes_[np.argmax(weighted, axis=1)]
