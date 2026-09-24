# component: {"name": "voting_ensemble_v2", "field": "model", "class_name": "VotingEnsembleV2", "description": "Adds a distance-weighted KNN voter to the existing HGB+ET+SVC ensemble for extra diversity, since Fourier-coefficient features tend to have locally coherent neighborhoods that tree/kernel models miss."}

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import HistGradientBoostingClassifier, ExtraTreesClassifier, RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
import numpy as np

class VotingEnsembleV2(BaseEstimator, ClassifierMixin):
    def __init__(self, random_state=42):
        self.random_state = random_state

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.hgb_ = HistGradientBoostingClassifier(random_state=self.random_state).fit(X, y)
        self.et_ = ExtraTreesClassifier(n_estimators=300, random_state=self.random_state).fit(X, y)
        self.svc_ = SVC(probability=True, random_state=self.random_state, kernel='rbf', C=10, gamma='scale').fit(X, y)
        self.knn_ = KNeighborsClassifier(n_neighbors=5, weights='distance').fit(X, y)
        return self

    def predict_proba(self, X):
        p1 = self.hgb_.predict_proba(X)
        p2 = self.et_.predict_proba(X)
        p3 = self.svc_.predict_proba(X)
        p4 = self.knn_.predict_proba(X)
        return (p1 + p2 + p3 + p4) / 4.0

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]
