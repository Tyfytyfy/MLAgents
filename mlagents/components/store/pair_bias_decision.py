# component: {"name": "pair_bias_decision", "field": "decision", "class_name": "PairBiasDecision", "description": "Decision rule tuning a single additive log-bias for the most under-recalled class (7) via OOF grid search, correcting the AUC-accuracy gap without touching other class boundaries."}

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import StratifiedKFold

class PairBiasDecision(BaseEstimator, ClassifierMixin):
    """Wraps a base estimator. On mfeat-fourier the dominant error is a single confusion
    pair (true class '1' vs true class '7', ~170 of ~300 total errors) while ROC-AUC (0.985)
    is far above accuracy (0.852), meaning the ranking is fine but the boundary between just
    this pair is shifted. Instead of correcting all 10 classes (which overfits on noisy OOF
    estimates, as tried and it hurt), this rule tunes ONE scalar additive log-bias applied
    only to class `pos` (added to its log-proba before argmax) via out-of-fold proba computed
    with internal StratifiedKFold on the training fold, grid-searching to maximize overall
    accuracy. Leaves all other classes' decision boundaries untouched."""
    def __init__(self, estimator=None, pos_class=7, n_splits=5, grid=None, random_state=42):
        self.estimator = estimator
        self.pos_class = pos_class
        self.n_splits = n_splits
        self.grid = grid
        self.random_state = random_state

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        n_classes = len(self.classes_)
        cls_index = {c: i for i, c in enumerate(self.classes_)}
        y_idx = np.array([cls_index[v] for v in y])
        pos_idx = cls_index[self.pos_class]

        skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        oof_proba = np.zeros((len(y), n_classes))
        for tr, te in skf.split(X, y):
            Xtr = X.iloc[tr] if hasattr(X, "iloc") else X[tr]
            Xte = X.iloc[te] if hasattr(X, "iloc") else X[te]
            ytr = y[tr]
            est = clone(self.estimator).fit(Xtr, ytr)
            proba = est.predict_proba(Xte)
            col_map = {c: i for i, c in enumerate(est.classes_)}
            aligned = np.zeros((proba.shape[0], n_classes))
            for c, i in col_map.items():
                aligned[:, cls_index[c]] = proba[:, i]
            oof_proba[te] = aligned

        log_p = np.log(np.clip(oof_proba, 1e-9, 1.0))
        grid = self.grid if self.grid is not None else np.linspace(-2.0, 2.0, 41)
        best_bias, best_acc = 0.0, -1.0
        for b in grid:
            bias_vec = np.zeros(n_classes)
            bias_vec[pos_idx] = b
            pred = np.argmax(log_p + bias_vec, axis=1)
            acc = np.mean(pred == y_idx)
            if acc > best_acc:
                best_acc = acc
                best_bias = b

        self.bias_ = best_bias
        self.pos_idx_ = pos_idx
        self.estimator_ = clone(self.estimator).fit(X, y)
        return self

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

    def predict(self, X):
        proba = self.estimator_.predict_proba(X)
        col_map = {c: i for i, c in enumerate(self.estimator_.classes_)}
        n_classes = len(self.classes_)
        aligned = np.zeros((proba.shape[0], n_classes))
        for c, i in col_map.items():
            aligned[:, list(self.classes_).index(c)] = proba[:, i]
        log_p = np.log(np.clip(aligned, 1e-9, 1.0))
        bias_vec = np.zeros(n_classes)
        bias_vec[self.pos_idx_] = self.bias_
        idx = np.argmax(log_p + bias_vec, axis=1)
        return self.classes_[idx]
