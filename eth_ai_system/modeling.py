from __future__ import annotations

from pathlib import Path

import numpy as np
from joblib import dump, load
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline


class MetaModel:
    """Classifier + regressor used as a signal filter and score model."""

    def __init__(
        self,
        n_estimators: int = 300,
        max_depth: int = 8,
        random_state: int = 42,
        n_jobs: int = 1,
    ) -> None:
        self.cls = make_pipeline(
            SimpleImputer(),
            RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                class_weight="balanced_subsample",
                random_state=random_state,
                n_jobs=n_jobs,
            ),
        )
        self.reg = make_pipeline(
            SimpleImputer(),
            RandomForestRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                random_state=random_state,
                n_jobs=n_jobs,
            ),
        )

    def fit(self, X, y_cls, y_reg) -> "MetaModel":
        self.cls.fit(X, y_cls)
        self.reg.fit(X, y_reg)
        return self

    def predict(self, X) -> tuple[np.ndarray, np.ndarray]:
        proba = self.cls.predict_proba(X)
        classes = list(self.cls.steps[-1][1].classes_)
        if 1 in classes:
            p = proba[:, classes.index(1)]
        else:
            p = np.zeros(len(X), dtype=float)
        r = self.reg.predict(X)
        return p, r

    def save(self, path: str | Path) -> None:
        dump(self, path)

    @staticmethod
    def load(path: str | Path) -> "MetaModel":
        return load(path)


def chronological_split(df, train_frac: float = 0.6, valid_frac: float = 0.2):
    n = len(df)
    t1 = int(n * train_frac)
    t2 = int(n * (train_frac + valid_frac))
    return df.iloc[:t1], df.iloc[t1:t2], df.iloc[t2:]
