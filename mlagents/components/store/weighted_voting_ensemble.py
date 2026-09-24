# component: {"name": "weighted_voting_ensemble", "field": "model", "class_name": "WeightedVotingEnsemble", "description": ""}
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import HistGradientBoostingClassifier, ExtraTreesClassifier, RandomForestClassifier
from sklearn.svm import SVC
import numpy as np

class WeightedVotingEnsemble(BaseEstimator, ClassifierMixin):
    def __init__(self, random_state=42, w_hgb=2.0, w_et=1.0, w_rf=1.0, w_svc=1.5):
        self.random_state = random_state
        self.w_hgb = w_hgb
        self.w_et = w_et
        self.w_rf = w_rf
        self.w_svc = w_svc

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.hgb_ = HistGradientBoostingClassifier(random_state=self.random_state).fit(X, y)
        self.et_ = ExtraTreesClassifier(n_estimators=300, random_state=self.random_state).fit(X, y)
        self.rf_ = RandomForestClassifier(n_estimators=300, random_state=self.random_state).fit(X, y)
        self.svc_ = SVC(probability=True, random_state=self.random_state, kernel='rbf', C=10, gamma='scale').fit(X, y)
        return self

    def predict_proba(self, X):
        p1 = self.hgb_.predict_proba(X)
        p2 = self.et_.predict_proba(X)
        p3 = self.rf_.predict_proba(X)
        p4 = self.svc_.predict_proba(X)
        total_w = self.w_hgb + self.w_et + self.w_rf + self.w_svc
        return (self.w_hgb * p1 + self.w_et * p2 + self.w_rf * p3 + self.w_svc * p4) / total_w

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]
