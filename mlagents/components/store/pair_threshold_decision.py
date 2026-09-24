# component: {"name": "pair_threshold_decision", "field": "decision", "class_name": "PairThresholdDecision", "description": "Tunes a probability-ratio threshold between the two most confused classes (1 and 2) via internal OOF CV, leaving other class decisions untouched."}

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score

class PairThresholdDecision(BaseEstimator, ClassifierMixin):
    """Keeps normal argmax decision, but for the specific confusable pair of
    classes (class_a, class_b) applies a tuned probability-ratio threshold
    (found via internal out-of-fold CV) to decide between them whenever
    either is the top-1 or top-2 candidate. Targets the 1<->2 confusion
    pair which drives most errors despite high ROC-AUC on this dataset."""

    def __init__(self, estimator=None, class_a=1, class_b=2, cv=5, random_state=42):
        self.estimator = estimator
        self.class_a = class_a
        self.class_b = class_b
        self.cv = cv
        self.random_state = random_state

    def _apply_threshold(self, proba, classes, thresh):
        pred = classes[np.argmax(proba, axis=1)]
        try:
            ia = np.where(classes == self.class_a)[0][0]
            ib = np.where(classes == self.class_b)[0][0]
        except IndexError:
            return pred
        mask = np.isin(pred, [self.class_a, self.class_b])
        if mask.any():
            pa = proba[mask, ia]
            pb = proba[mask, ib]
            denom = pa + pb
            denom[denom == 0] = 1e-9
            ratio = pa / denom
            new_pred = np.where(ratio >= thresh, self.class_a, self.class_b)
            pred = pred.copy()
            pred[mask] = new_pred
        return pred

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
            for ci, cls in enumerate(est.classes_):
                col = np.where(self.classes_ == cls)[0][0]
                oof_proba[te, col] = proba[:, ci]

        best_t = 0.5
        best_acc = accuracy_score(y_arr, self._apply_threshold(oof_proba, self.classes_, 0.5))
        for t in np.arange(0.05, 0.96, 0.025):
            pred = self._apply_threshold(oof_proba, self.classes_, t)
            acc = accuracy_score(y_arr, pred)
            if acc > best_acc + 1e-9:
                best_acc = acc
                best_t = t
        self.threshold_ = best_t

        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X, y_arr)
        return self

    def predict_proba(self, X):
        proba = self.estimator_.predict_proba(X)
        out = np.zeros((proba.shape[0], len(self.classes_)))
        for ci, cls in enumerate(self.estimator_.classes_):
            col = np.where(self.classes_ == cls)[0][0]
            out[:, col] = proba[:, ci]
        return out

    def predict(self, X):
        proba = self.predict_proba(X)
        return self._apply_threshold(proba, self.classes_, self.threshold_)
