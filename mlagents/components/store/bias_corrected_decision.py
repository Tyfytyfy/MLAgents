# component: {"name": "bias_corrected_decision", "field": "decision", "class_name": "BiasCorrectedDecision", "description": "Decision rule that learns per-class additive log-probability bias via internal out-of-fold coordinate ascent (fixes argmax misplacement given AUC>>accuracy) instead of a fixed confusion-pair override."}

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import StratifiedKFold

class BiasCorrectedDecision(BaseEstimator, ClassifierMixin):
    """Wraps a base estimator. Since ROC-AUC (0.985) is far above accuracy (0.852) on
    mfeat-fourier, the base model ranks classes well but the raw argmax boundary is
    mis-placed for a few confusable class pairs (esp. 1 vs 7). This wrapper computes
    out-of-fold predict_proba on the training fold via internal StratifiedKFold, then
    learns a per-class additive log-bias vector by coordinate ascent (hill-climbing on
    OOF accuracy) so that decisions become bias-corrected: argmax(log(proba)+bias).
    At predict time the same bias is added to the base estimator's proba before argmax."""
    def __init__(self, estimator=None, n_splits=5, n_iter=25, step=0.15, random_state=42):
        self.estimator = estimator
        self.n_splits = n_splits
        self.n_iter = n_iter
        self.step = step
        self.random_state = random_state

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        n_classes = len(self.classes_)
        cls_index = {c: i for i, c in enumerate(self.classes_)}
        y_idx = np.array([cls_index[v] for v in y])

        skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        oof_proba = np.zeros((len(y), n_classes))
        for tr, te in skf.split(X, y):
            Xtr = X.iloc[tr] if hasattr(X, "iloc") else X[tr]
            Xte = X.iloc[te] if hasattr(X, "iloc") else X[te]
            ytr = y[tr]
            est = clone(self.estimator).fit(Xtr, ytr)
            proba = est.predict_proba(Xte)
            # align columns to self.classes_ order
            col_map = {c: i for i, c in enumerate(est.classes_)}
            aligned = np.zeros((proba.shape[0], n_classes))
            for c, i in col_map.items():
                aligned[:, cls_index[c]] = proba[:, i]
            oof_proba[te] = aligned

        log_p = np.log(np.clip(oof_proba, 1e-9, 1.0))
        bias = np.zeros(n_classes)

        def acc_with_bias(b):
            pred = np.argmax(log_p + b, axis=1)
            return np.mean(pred == y_idx)

        best_acc = acc_with_bias(bias)
        for _ in range(self.n_iter):
            improved = False
            for c in range(n_classes):
                for delta in (self.step, -self.step):
                    trial = bias.copy()
                    trial[c] += delta
                    a = acc_with_bias(trial)
                    if a > best_acc:
                        best_acc = a
                        bias = trial
                        improved = True
            if not improved:
                self.step *= 0.5
                if self.step < 1e-3:
                    break

        self.bias_ = bias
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
        idx = np.argmax(log_p + self.bias_, axis=1)
        return self.classes_[idx]
