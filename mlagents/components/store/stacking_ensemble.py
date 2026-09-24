# component: {"name": "stacking_ensemble", "field": "model", "class_name": "StackingEnsemble", "description": ""}
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import HistGradientBoostingClassifier, ExtraTreesClassifier, StackingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
import numpy as np

class StackingEnsemble(BaseEstimator, ClassifierMixin):
    def __init__(self, random_state=42):
        self.random_state = random_state

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        base_estimators = [
            ('hgb', HistGradientBoostingClassifier(random_state=self.random_state)),
            ('et', ExtraTreesClassifier(n_estimators=300, random_state=self.random_state)),
            ('svc', SVC(probability=True, random_state=self.random_state, kernel='rbf', C=10, gamma='scale')),
        ]
        self.stack_ = StackingClassifier(
            estimators=base_estimators,
            final_estimator=LogisticRegression(max_iter=2000, random_state=self.random_state),
            stack_method='predict_proba',
            cv=5,
            n_jobs=None,
        )
        self.stack_.fit(X, y)
        return self

    def predict_proba(self, X):
        return self.stack_.predict_proba(X)

    def predict(self, X):
        return self.stack_.predict(X)
