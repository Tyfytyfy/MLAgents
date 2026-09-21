# component: {"name": "mixed_type_encoder", "field": "scaler", "class_name": "MixedTypeEncoder", "description": "one-hot for low-cardinality columns, passthrough otherwise"}

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class MixedTypeEncoder(BaseEstimator, TransformerMixin):
    """One-hot for low-cardinality columns, passthrough for the rest.

    Columns with at most `max_levels` distinct values are treated as nominal; unseen
    levels at transform time map to all-zero rows for that column.
    """

    def __init__(self, max_levels=6):
        self.max_levels = max_levels

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.columns_ = list(X.columns)
        self.levels_ = {}
        for c in self.columns_:
            vals = pd.unique(X[c].dropna())
            if len(vals) <= self.max_levels:
                self.levels_[c] = sorted(vals.tolist())
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        out = []
        for c in self.columns_:
            col = X[c]
            if c in self.levels_:
                for lv in self.levels_[c]:
                    out.append((col == lv).astype(float).to_numpy())
            else:
                out.append(pd.to_numeric(col, errors="coerce").fillna(0).to_numpy(dtype=float))
        return np.column_stack(out) if out else np.zeros((len(X), 0))
