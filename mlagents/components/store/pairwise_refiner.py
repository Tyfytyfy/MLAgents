# component: {"name": "pairwise_refiner", "field": "decision", "class_name": "PairwiseRefiner", "description": "Decision rule that overrides base predictions on the specific 1-vs-7 confusion pair (dominant error source, 169/2000 misclassifications) using a dedicated binary SVC, leaving all other class decisions untouched."}

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline as SkPipeline

class PairwiseRefiner(BaseEstimator, ClassifierMixin):
    """Wraps a base estimator; for the single most-confused class pair (default 1 vs 7 for
    mfeat-fourier, where ROC-AUC >> accuracy shows the ranking is fine but the boundary
    between these two specific classes is bad) trains a dedicated binary SVC on the raw
    features and uses it to override the base prediction whenever the base model predicts
    one of the two pair classes. Leaves all other predictions untouched."""
    def __init__(self, estimator=None, pair=(1, 7)):
        self.estimator = estimator
        self.pair = pair

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.estimator_ = clone(self.estimator).fit(X, y)
        a, b = self.pair
        mask = np.isin(y, [a, b])
        self.pair_clf_ = None
        if mask.sum() >= 10 and len(np.unique(y[mask])) == 2:
            Xp = X.iloc[mask] if hasattr(X, "iloc") else X[mask]
            yp = y[mask]
            self.pair_clf_ = SkPipeline([
                ("scaler", StandardScaler()),
                ("svc", SVC(kernel="rbf", C=10, gamma="scale")),
            ]).fit(Xp, yp)
        return self

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

    def predict(self, X):
        base_pred = np.asarray(self.estimator_.predict(X))
        if self.pair_clf_ is not None:
            a, b = self.pair
            mask = np.isin(base_pred, [a, b])
            if mask.any():
                Xsub = X.iloc[mask] if hasattr(X, "iloc") else X[mask]
                sub_pred = self.pair_clf_.predict(Xsub)
                base_pred = base_pred.copy()
                base_pred[mask] = sub_pred
        return base_pred
