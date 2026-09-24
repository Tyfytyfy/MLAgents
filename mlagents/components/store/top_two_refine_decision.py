# component: {"name": "top_two_refine_decision", "field": "decision", "class_name": "TopTwoRefineDecision", "description": "Refines predictions only for rows where the top-2 predicted classes are the confused pair (1,2), using a dedicated binary classifier on raw features."}
import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.linear_model import LogisticRegression

class TopTwoRefineDecision(BaseEstimator):
    """Wraps a base pipeline; when the two highest-probability classes for a row are
    the most-confused pair (classes 1 and 2 on this dataset), a dedicated binary
    logistic regression - trained only on rows of those two classes - re-decides
    between them using the raw features. This targets the specific 1<->2 confusion
    (68+62 of the errors) without touching easy rows, unlike a global proba
    reweighting which shifts all rows uniformly."""

    def __init__(self, estimator=None, class_a=1, class_b=2):
        self.estimator = estimator
        self.class_a = class_a
        self.class_b = class_b

    def fit(self, X, y):
        y = np.asarray(y) if not hasattr(y, "iloc") else y
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X, y)

        y_arr = np.asarray(y)
        mask = np.isin(y_arr, [self.class_a, self.class_b])
        self.refiner_ = None
        if mask.sum() >= 10 and len(np.unique(y_arr[mask])) == 2:
            if hasattr(X, "iloc"):
                Xm = X.loc[np.asarray(mask)] if hasattr(mask, "index") else X.iloc[np.where(mask)[0]]
            else:
                Xm = X[mask]
            self.refiner_ = LogisticRegression(max_iter=1000)
            self.refiner_.fit(Xm, y_arr[mask])
        return self

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

    def predict(self, X):
        proba = self.estimator_.predict_proba(X)
        classes = np.asarray(self.estimator_.classes_)
        pred = classes[np.argmax(proba, axis=1)]

        if self.refiner_ is not None:
            order = np.argsort(-proba, axis=1)
            top1 = classes[order[:, 0]]
            top2 = classes[order[:, 1]]
            ambiguous = ((top1 == self.class_a) & (top2 == self.class_b)) | \
                        ((top1 == self.class_b) & (top2 == self.class_a))
            if ambiguous.any():
                if hasattr(X, "iloc"):
                    Xa = X.iloc[np.where(ambiguous)[0]]
                else:
                    Xa = X[ambiguous]
                refined = self.refiner_.predict(Xa)
                pred = pred.copy()
                pred[ambiguous] = refined
        return pred
