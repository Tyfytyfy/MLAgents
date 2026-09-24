# component: {"name": "weighted_voting_v2", "field": "model", "class_name": "WeightedVotingV2", "description": "Weighted soft-voting ensemble of tuned HGB, ExtraTrees, RandomForest and SVC with accuracy-informed weights to squeeze extra performance over equal-weight voting."}

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import HistGradientBoostingClassifier, ExtraTreesClassifier, RandomForestClassifier
from sklearn.svm import SVC
import numpy as np

class WeightedVotingV2(BaseEstimator, ClassifierMixin):
    def __init__(self, random_state=42):
        self.random_state = random_state

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.hgb_ = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                                     random_state=self.random_state).fit(X, y)
        self.et_ = ExtraTreesClassifier(n_estimators=500, max_features='sqrt',
                                          random_state=self.random_state).fit(X, y)
        self.rf_ = RandomForestClassifier(n_estimators=500, max_features='sqrt',
                                            random_state=self.random_state).fit(X, y)
        self.svc_ = SVC(probability=True, kernel='rbf', C=20, gamma=0.01,
                         random_state=self.random_state).fit(X, y)
        return self

    def predict_proba(self, X):
        p1 = self.hgb_.predict_proba(X)
        p2 = self.et_.predict_proba(X)
        p3 = self.rf_.predict_proba(X)
        p4 = self.svc_.predict_proba(X)
        return (0.35 * p1 + 0.25 * p2 + 0.2 * p3 + 0.2 * p4)

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]
