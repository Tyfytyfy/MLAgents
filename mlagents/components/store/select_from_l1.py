# component: {"name": "select_from_l1", "field": "selector", "class_name": "SelectFromL1", "description": ""}

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression

class SelectFromL1(BaseEstimator, TransformerMixin):
    """Selects features whose L1-regularized logistic regression coefficient
    (max abs across classes) is above a threshold fraction of the max coefficient.
    Helps on vehicle silhouette data where several geometric features are
    redundant/collinear; keeps only those linearly informative for the classes."""
    def __init__(self, C=1.0, threshold=0.02, random_state=42):
        self.C = C
        self.threshold = threshold
        self.random_state = random_state

    def fit(self, X, y=None):
        Xa = np.asarray(X)
        lr = LogisticRegression(penalty='l1', solver='liblinear', C=self.C,
                                 random_state=self.random_state, max_iter=1000)
        lr.fit(Xa, y)
        coef = np.abs(lr.coef_).max(axis=0)
        maxc = coef.max() if coef.max() > 0 else 1.0
        self.mask_ = coef >= (self.threshold * maxc)
        if not self.mask_.any():
            self.mask_[:] = True
        return self

    def transform(self, X):
        Xa = np.asarray(X)
        return Xa[:, self.mask_]
