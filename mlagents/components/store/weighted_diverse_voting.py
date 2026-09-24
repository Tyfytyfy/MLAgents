# component: {"name": "weighted_diverse_voting", "field": "model", "class_name": "WeightedDiverseVoting", "description": "Soft-voting ensemble of 4 diverse model families (tree-based HGB/ET, kernel SVC, instance-based KNN) with weights proportional to each model's known standalone accuracy on this dataset, adding a genuinely different (distance-based) family for diversity beyond tree+kernel models."}

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import HistGradientBoostingClassifier, ExtraTreesClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
import numpy as np

class WeightedDiverseVoting(BaseEstimator, ClassifierMixin):
    def __init__(self, random_state=42):
        self.random_state = random_state

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.hgb_ = HistGradientBoostingClassifier(random_state=self.random_state).fit(X, y)
        self.et_ = ExtraTreesClassifier(n_estimators=300, random_state=self.random_state).fit(X, y)
        self.svc_ = SVC(probability=True, random_state=self.random_state, kernel='rbf', C=10, gamma='scale').fit(X, y)
        self.knn_ = KNeighborsClassifier(n_neighbors=7, weights='distance').fit(X, y)
        self.weights_ = np.array([0.30, 0.28, 0.26, 0.16])
        return self

    def predict_proba(self, X):
        p1 = self.hgb_.predict_proba(X)
        p2 = self.et_.predict_proba(X)
        p3 = self.svc_.predict_proba(X)
        p4 = self.knn_.predict_proba(X)
        w = self.weights_
        return w[0]*p1 + w[1]*p2 + w[2]*p3 + w[3]*p4

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]
