"""Register three hand-written components - the test of whether the *space* is the limit.

The loop, the surrogate and three LLMs all sit within noise of a plain SVC on cmc; the
history ensemble gains nothing. Before paying an LLM to invent components, check whether
any component outside sklearn's stock classes moves the report-fold score at all.

Each component targets a measured weakness:
  class_prior_adjust   - AUC 0.745 vs accuracy 0.56, class-1 recall 0.36 on cmc: the model
                         ranks well and cuts badly. Learns per-class probability weights on
                         out-of-fold predictions inside the training fold.
  mixed_type_encoder   - every column is LabelEncoded, so nominal columns (occupation,
                         media exposure) become fake ordinals. Low-cardinality integer
                         columns get one-hot, the rest pass through.
  conflict_dedup       - 32% of duplicated feature vectors on cmc carry conflicting labels.
                         Drops training rows whose exact twins disagree with them (never
                         touches the test fold - it is a sampler step inside the pipeline).

Usage: python -m analysis.define_manual_components [--overwrite]
"""

import argparse

from mlagents.components.registry import define

CLASS_PRIOR_ADJUST = '''
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import StratifiedKFold, cross_val_predict


class ClassPriorAdjust(BaseEstimator, ClassifierMixin):
    """argmax(p(x) * w) with w tuned on out-of-fold probabilities of the training data.

    Coordinate ascent on log-weights; the fold used to tune w never overlaps the rows
    the wrapped estimator is finally fitted on only through the OOF construction, so no
    row scores itself.
    """

    def __init__(self, estimator=None, inner_splits=3, grid=(0.5, 0.7, 0.85, 1.0, 1.2, 1.5, 2.0),
                 rounds=2, random_state=42):
        self.estimator = estimator
        self.inner_splits = inner_splits
        self.grid = grid
        self.rounds = rounds
        self.random_state = random_state

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        cv = StratifiedKFold(n_splits=self.inner_splits, shuffle=True, random_state=self.random_state)
        oof = cross_val_predict(clone(self.estimator), X, y, cv=cv, method="predict_proba")
        w = np.ones(len(self.classes_))
        best = (oof.argmax(1) == np.searchsorted(self.classes_, y)).mean()
        target = np.searchsorted(self.classes_, y)
        for _ in range(self.rounds):
            for k in range(len(w)):
                for g in self.grid:
                    trial = w.copy(); trial[k] = g
                    acc = ((oof * trial).argmax(1) == target).mean()
                    if acc > best + 1e-9:
                        best, w = acc, trial
        self.weights_ = w
        self.estimator_ = clone(self.estimator).fit(X, y)
        return self

    def predict_proba(self, X):
        p = self.estimator_.predict_proba(X) * self.weights_
        return p / p.sum(1, keepdims=True)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]
'''

MIXED_TYPE_ENCODER = '''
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
'''

CONFLICT_DEDUP = '''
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
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--csv", default="data/suites/cc18/cmc/cmc.csv")
    ap.add_argument("--target", default="Contraceptive_method_used")
    args = ap.parse_args()
    specs = [
        ("class_prior_adjust", "decision", "ClassPriorAdjust", CLASS_PRIOR_ADJUST,
         "per-class probability weights tuned on OOF predictions inside the training fold"),
        ("mixed_type_encoder", "scaler", "MixedTypeEncoder", MIXED_TYPE_ENCODER,
         "one-hot for low-cardinality columns, passthrough otherwise"),
        ("conflict_dedup", "sampler", "ConflictDedup", CONFLICT_DEDUP,
         "drop training rows whose exact twins carry a conflicting label"),
    ]
    for name, field, cls, code, desc in specs:
        ok, msg = define(name, field, cls, code, desc, csv_path=args.csv, target=args.target,
                         overwrite=args.overwrite)
        print(("OK  " if ok else "FAIL"), name, "-", msg)


if __name__ == "__main__":
    main()
