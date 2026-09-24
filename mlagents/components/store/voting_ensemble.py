# component: {"name": "voting_ensemble", "field": "model", "class_name": "VotingEnsemble", "description": ""}

from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import HistGradientBoostingClassifier, ExtraTreesClassifier, RandomForestClassifier
from sklearn.svm import SVC
import numpy as np

class VotingEnsemble(BaseEstimator, ClassifierMixin):
    def __init__(self, random_state=42):
        self.random_state = random_state

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.hgb_ = HistGradientBoostingClassifier(random_state=self.random_state).fit(X, y)
        self.et_ = ExtraTreesClassifier(n_estimators=300, random_state=self.random_state).fit(X, y)
        self.svc_ = SVC(probability=True, random_state=self.random_state, kernel='rbf', C=10, gamma='scale').fit(X, y)
        return self

    def predict_proba(self, X):
        p1 = self.hgb_.predict_proba(X)
        p2 = self.et_.predict_proba(X)
        p3 = self.svc_.predict_proba(X)
        return (p1 + p2 + p3) / 3.0

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]
