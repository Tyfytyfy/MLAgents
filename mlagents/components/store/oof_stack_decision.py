# component: {"name": "oof_stack_decision", "field": "decision", "class_name": "OOFStackDecision", "description": "Meta-logistic-regression decision rule stacked on out-of-fold base-model probabilities to recalibrate the decision boundary where ROC-AUC exceeds raw accuracy."}
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression


class OOFStackDecision(BaseEstimator, ClassifierMixin):
    """Wraps a probabilistic classifier: builds out-of-fold class probabilities on the
    training data, then fits a small logistic-regression meta-model on top of those
    probabilities to recalibrate the decision boundary. Useful here because ROC-AUC (0.94)
    is far above accuracy (0.79): the base model ranks classes well but its raw argmax
    cutoff is suboptimal, especially between the two confusable classes (1 and 2). The
    meta-model learns better cutoffs/interactions between class probabilities than a plain
    argmax or per-class scalar weight."""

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

        meta = LogisticRegression(max_iter=1000, random_state=42)
        meta.fit(oof_proba, y)

        self.meta_ = meta
        self.classes_ = classes
        self.estimator_ = clone(estimator)
        self.estimator_.fit(X, y)
        return self

    def _aligned_base_proba(self, X):
        proba = self.estimator_.predict_proba(X)
        aligned = np.zeros((proba.shape[0], len(self.classes_)))
        for j, c in enumerate(self.estimator_.classes_):
            col = np.where(self.classes_ == c)[0][0]
            aligned[:, col] = proba[:, j]
        return aligned

    def predict_proba(self, X):
        aligned = self._aligned_base_proba(X)
        meta_proba = self.meta_.predict_proba(aligned)
        out = np.zeros((aligned.shape[0], len(self.classes_)))
        for j, c in enumerate(self.meta_.classes_):
            col = np.where(self.classes_ == c)[0][0]
            out[:, col] = meta_proba[:, j]
        return out

    def predict(self, X):
        aligned = self._aligned_base_proba(X)
        return self.meta_.predict(aligned)
