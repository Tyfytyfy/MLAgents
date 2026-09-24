# component: {"name": "pair_logit_shift", "field": "decision", "class_name": "PairLogitShift", "description": "Wraps the base pipeline; learns a single scalar shift (via internal 5-fold OOF search) applied to the log-odds between the two persistently confused classes (1 and 2) to correct systematic bias in the base classifier's probability estimates for that pair, leaving all other class decisions untouched."}

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import StratifiedKFold


class PairLogitShift(BaseEstimator, ClassifierMixin):
    def __init__(self, estimator=None, class_a=1, class_b=2):
        self.estimator = estimator
        self.class_a = class_a
        self.class_b = class_b

    def _get_col(self, proba, classes, cls):
        idx = np.where(classes == cls)[0]
        if len(idx) == 0:
            return None
        return proba[:, idx[0]]

    def fit(self, X, y):
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X, y)
        self.classes_ = self.estimator_.classes_

        y_arr = np.asarray(y)
        if hasattr(X, 'iloc'):
            X_reset = X.reset_index(drop=True)
        else:
            X_reset = X
        y_reset = y_arr

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        oof_proba = None
        classes_ref = None

        for tr, te in cv.split(X_reset, y_reset):
            if hasattr(X_reset, 'iloc'):
                X_tr, X_te = X_reset.iloc[tr], X_reset.iloc[te]
            else:
                X_tr, X_te = X_reset[tr], X_reset[te]
            y_tr = y_reset[tr]
            est = clone(self.estimator)
            est.fit(X_tr, y_tr)
            p = est.predict_proba(X_te)
            if oof_proba is None:
                oof_proba = np.zeros((len(y_reset), p.shape[1]))
                classes_ref = est.classes_
            oof_proba[te] = p

        pa = self._get_col(oof_proba, classes_ref, self.class_a)
        pb = self._get_col(oof_proba, classes_ref, self.class_b)

        self.delta_ = 0.0
        if pa is not None and pb is not None:
            eps = 1e-9
            logit_diff = np.log((pb + eps) / (pa + eps))
            best_delta, best_acc = 0.0, -1.0
            preds_base = np.asarray(self.classes_)[np.argmax(oof_proba, axis=1)]
            for delta in np.arange(-3.0, 3.01, 0.2):
                preds = preds_base.copy()
                mask = np.isin(preds_base, [self.class_a, self.class_b])
                shifted = logit_diff[mask] + delta
                new_pred = np.where(shifted > 0, self.class_b, self.class_a)
                preds[mask] = new_pred
                acc = np.mean(preds == y_reset)
                if acc > best_acc:
                    best_acc = acc
                    best_delta = delta
            self.delta_ = float(best_delta)

        return self

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

    def predict(self, X):
        proba = self.estimator_.predict_proba(X)
        classes = np.asarray(self.classes_)
        preds = classes[np.argmax(proba, axis=1)]

        pa = self._get_col(proba, classes, self.class_a)
        pb = self._get_col(proba, classes, self.class_b)
        if pa is not None and pb is not None and self.delta_ != 0.0:
            eps = 1e-9
            logit_diff = np.log((pb + eps) / (pa + eps))
            mask = np.isin(preds, [self.class_a, self.class_b])
            shifted = logit_diff[mask] + self.delta_
            new_pred = np.where(shifted > 0, self.class_b, self.class_a)
            preds[mask] = new_pred

        return preds
