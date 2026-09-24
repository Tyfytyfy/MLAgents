# component: {"name": "pair_margin_shift", "field": "decision", "class_name": "PairMarginShift", "description": "Wraps the base pipeline; using 3-fold OOF probabilities from the base estimator, finds a single scalar shift on the raw probability margin (P(class_b)-P(class_a)) between the two chronically confused classes (1,2) that maximizes OOF accuracy, then applies that shift only when the top prediction is one of these two classes, correcting a systematic bias without touching decisions for other classes."}

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import StratifiedKFold


class PairMarginShift(BaseEstimator, ClassifierMixin):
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

        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        oof_proba = None
        classes_ref = None

        for tr, te in cv.split(X_reset, y_arr):
            if hasattr(X_reset, 'iloc'):
                X_tr, X_te = X_reset.iloc[tr], X_reset.iloc[te]
            else:
                X_tr, X_te = X_reset[tr], X_reset[te]
            y_tr = y_arr[tr]
            est = clone(self.estimator)
            est.fit(X_tr, y_tr)
            p = est.predict_proba(X_te)
            if oof_proba is None:
                oof_proba = np.zeros((len(y_arr), p.shape[1]))
                classes_ref = est.classes_
            oof_proba[te] = p

        pa = self._get_col(oof_proba, classes_ref, self.class_a)
        pb = self._get_col(oof_proba, classes_ref, self.class_b)

        self.delta_ = 0.0
        if pa is not None and pb is not None:
            margin = pb - pa
            preds_base = np.asarray(self.classes_)[np.argmax(oof_proba, axis=1)]
            best_delta, best_acc = 0.0, -1.0
            for delta in np.arange(-0.5, 0.51, 0.02):
                preds = preds_base.copy()
                mask = np.isin(preds_base, [self.class_a, self.class_b])
                new_pred = np.where(margin[mask] + delta > 0, self.class_b, self.class_a)
                preds[mask] = new_pred
                acc = np.mean(preds == y_arr)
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
            margin = pb - pa
            mask = np.isin(preds, [self.class_a, self.class_b])
            new_pred = np.where(margin[mask] + self.delta_ > 0, self.class_b, self.class_a)
            preds[mask] = new_pred

        return preds
