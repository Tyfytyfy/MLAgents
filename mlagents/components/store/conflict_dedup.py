# component: {"name": "conflict_dedup", "field": "sampler", "class_name": "ConflictDedup", "description": "drop training rows whose exact twins carry a conflicting label"}

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator


class ConflictDedup(BaseEstimator):
    """Drops training rows whose exact feature-vector twins carry a different majority label.

    Sampler step (fit_resample): acts only on the rows it is fitted on, i.e. the training
    part of a fold. Rows without twins, and twins that agree, are kept.
    """

    _sampling_type = "clean-sampling"

    def __init__(self, min_group=2):
        self.min_group = min_group

    def fit(self, X, y=None):
        return self

    def fit_resample(self, X, y):
        Xd = pd.DataFrame(X).reset_index(drop=True)
        ys = pd.Series(np.asarray(y)).reset_index(drop=True)
        key = Xd.astype(str).agg("|".join, axis=1)
        keep = np.ones(len(Xd), dtype=bool)
        for _, idx in key.groupby(key).indices.items():
            if len(idx) < self.min_group:
                continue
            labels = ys.iloc[idx]
            majority = labels.value_counts().index[0]
            keep[idx[labels.to_numpy() != majority]] = False
        if keep.sum() < 2 or ys[keep].nunique() < 2:
            return X, y
        Xk = Xd[keep]
        yk = ys[keep]
        return (Xk if isinstance(X, pd.DataFrame) else Xk.to_numpy()), yk.to_numpy()
