# component: {"name": "oof_pair_platt", "field": "decision", "class_name": "OofPairPlatt", "description": "Wraps the base pipeline; using 5-fold OOF probabilities (matching the base stacking's internal cv), fits a 1-D logistic (Platt) recalibration of the probability margin between classes 1 and 2 restricted to samples where the base model's top prediction is one of these two, then applies it at predict time only for those ambiguous samples - correcting systematic bias in that specific decision boundary while leaving all other classes untouched."}

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression


class OofPairPlatt(BaseEstimator, ClassifierMixin):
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

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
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

        self.platt_ = None
        if pa is not None and pb is not None:
            preds_base = np.asarray(self.classes_)[np.argmax(oof_proba, axis=1)]
            mask = np.isin(preds_base, [self.class_a, self.class_b])
            if mask.sum() > 10:
                margin = (pb - pa)[mask].reshape(-1, 1)
                target = (y_arr[mask] == self.class_b).astype(int)
                if len(np.unique(target)) >= 2:
                    lr = LogisticRegression(max_iter=1000)
                    lr.fit(margin, target)
                    self.platt_ = lr

        return self

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

    def predict(self, X):
        proba = self.estimator_.predict_proba(X)
        classes = np.asarray(self.classes_)
        preds = classes[np.argmax(proba, axis=1)]

        pa = self._get_col(proba, classes, self.class_a)
        pb = self._get_col(proba, classes, self.class_b)
        if pa is not None and pb is not None and self.platt_ is not None:
            mask = np.isin(preds, [self.class_a, self.class_b])
            if mask.any():
                margin = (pb - pa)[mask].reshape(-1, 1)
                calib = self.platt_.predict_proba(margin)[:, 1]
                new_pred = np.where(calib > 0.5, self.class_b, self.class_a)
                preds[mask] = new_pred

        return preds
