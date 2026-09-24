# component: {"name": "pairwise_refinement_decision", "field": "decision", "class_name": "PairwiseRefinementDecision", "description": "Trains a dedicated pairwise logistic-regression tie-breaker for the single most confused true/predicted class pair (found via OOF cross_val_predict), overriding the base estimator's argmax only for samples predicted into that pair - targets the vehicle dataset's class 1 vs 2 confusion while leaving class 3 predictions untouched."}
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import cross_val_predict
from sklearn.linear_model import LogisticRegression


class PairwiseRefinementDecision(BaseEstimator, ClassifierMixin):
    """Wraps a probabilistic estimator; identifies the single most-confused
    true/predicted class pair from out-of-fold predictions on the training
    fold, and trains a small dedicated logistic-regression classifier on the
    raw features to re-decide only between those two classes whenever the
    base estimator's argmax falls into that pair. Useful when overall ROC-AUC
    is much higher than accuracy, meaning the ranking is fine but the
    boundary between two specific classes is the main source of errors."""

    def __init__(self, estimator=None):
        self.estimator = estimator

    def _to_rows(self, X, mask):
        if hasattr(X, "iloc"):
            return X.iloc[mask]
        return np.asarray(X)[mask]

    def fit(self, X, y):
        self.estimator_ = clone(self.estimator)
        y = np.asarray(y)
        self.classes_ = np.unique(y)

        try:
            proba_oof = cross_val_predict(clone(self.estimator), X, y, cv=5, method="predict_proba")
            pred_oof = self.classes_[np.argmax(proba_oof, axis=1)]
        except Exception:
            pred_oof = None

        self.estimator_.fit(X, y)

        self.pair_ = None
        self.pair_clf_ = None
        if pred_oof is not None:
            counts = {}
            for t, p in zip(y, pred_oof):
                if t != p:
                    key = tuple(sorted((t, p)))
                    counts[key] = counts.get(key, 0) + 1
            if counts:
                self.pair_ = max(counts, key=counts.get)
                a, b = self.pair_
                mask = np.isin(y, [a, b])
                if mask.sum() >= 20 and len(np.unique(y[mask])) == 2:
                    Xp = self._to_rows(X, mask)
                    yp = y[mask]
                    clf = LogisticRegression(max_iter=1000)
                    clf.fit(Xp, yp)
                    self.pair_clf_ = clf
        return self

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

    def predict(self, X):
        proba = self.predict_proba(X)
        pred = self.classes_[np.argmax(proba, axis=1)]
        if self.pair_ is not None and self.pair_clf_ is not None:
            a, b = self.pair_
            ambiguous = np.isin(pred, [a, b])
            if ambiguous.any():
                Xa = self._to_rows(X, ambiguous)
                refined = self.pair_clf_.predict(Xa)
                pred = pred.copy()
                pred[ambiguous] = refined
        return pred
