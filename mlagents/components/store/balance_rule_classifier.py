# component: {"name": "balance_rule_classifier", "field": "model", "class_name": "BalanceRuleClassifier", "description": "Deterministic rule classifier that reproduces the exact balance-scale physics rule from left/right weight*distance, robust to missing precomputed feature."}

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

class BalanceRuleClassifier(BaseEstimator, ClassifierMixin):
    """Deterministic classifier for the balance-scale dataset: uses the
    physical rule that generated the labels (sign of left torque minus right
    torque). Works whether or not a precomputed torque_diff column exists,
    falling back to computing it from left/right weight & distance columns.
    """
    def __init__(self, feature_name='torque_diff'):
        self.feature_name = feature_name

    def _get_col(self, X):
        if hasattr(X, 'columns'):
            if self.feature_name in X.columns:
                return np.asarray(X[self.feature_name])
            cols = {c.lower(): c for c in X.columns}
            try:
                lw = X[cols['left-weight']]
                ld = X[cols['left-distance']]
                rw = X[cols['right-weight']]
                rd = X[cols['right-distance']]
                return np.asarray(lw * ld - rw * rd)
            except Exception:
                arr = np.asarray(X)
                return arr[:, 0] * arr[:, 1] - arr[:, 2] * arr[:, 3]
        arr = np.asarray(X)
        return arr[:, 0] * arr[:, 1] - arr[:, 2] * arr[:, 3]

    def fit(self, X, y):
        y = np.asarray(y)
        col = self._get_col(X)
        self.classes_ = np.unique(y)
        self.map_ = {}
        for sign_val in (-1, 0, 1):
            mask = np.sign(col) == sign_val
            if mask.sum() > 0:
                vals, counts = np.unique(y[mask], return_counts=True)
                self.map_[sign_val] = vals[np.argmax(counts)]
        vals, counts = np.unique(y, return_counts=True)
        self.default_ = vals[np.argmax(counts)]
        return self

    def predict(self, X):
        col = self._get_col(X)
        signs = np.sign(col)
        return np.array([self.map_.get(s, self.default_) for s in signs])

    def predict_proba(self, X):
        col = self._get_col(X)
        signs = np.sign(col)
        n = len(self.classes_)
        proba = np.zeros((len(col), n))
        cls_index = {c: i for i, c in enumerate(self.classes_)}
        for i, s in enumerate(signs):
            c = self.map_.get(s, self.default_)
            proba[i, cls_index[c]] = 1.0
        return proba
