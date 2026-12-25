"""Fitted feature steps as scikit-learn transformers.

Why a transformer: PCA and K-means learn from data. If they are fitted on the whole
dataset before splitting, test-set information leaks into the training features.
Wrapping them in a transformer lets sklearn's Pipeline fit them on the training fold
only, and the fitted state ships inside the saved model for inference.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA


class PCAClusterAugmenter(BaseEstimator, TransformerMixin):
    """Adds pca_1..k (on normalised sensor axes) and one-hot K-means cluster ids
    (on the accelerometer axes) to a DataFrame."""

    def __init__(
        self,
        pca_cols=("acc_x", "acc_y", "acc_z", "gyr_x", "gyr_y", "gyr_z"),
        cluster_cols=("acc_x", "acc_y", "acc_z"),
        n_components: int = 3,
        n_clusters: int = 5,
        random_state: int = 42,
    ):
        self.pca_cols = pca_cols
        self.cluster_cols = cluster_cols
        self.n_components = n_components
        self.n_clusters = n_clusters
        self.random_state = random_state

    def _normalise(self, X: pd.DataFrame) -> np.ndarray:
        return (X[list(self.pca_cols)].to_numpy() - self.mean_) / self.range_

    def fit(self, X: pd.DataFrame, y=None):
        vals = X[list(self.pca_cols)].to_numpy(dtype=float)
        self.mean_ = vals.mean(axis=0)
        rng = vals.max(axis=0) - vals.min(axis=0)
        self.range_ = np.where(rng == 0, 1.0, rng)
        self.pca_ = PCA(n_components=self.n_components, random_state=self.random_state).fit(self._normalise(X))
        self.kmeans_ = KMeans(n_clusters=self.n_clusters, n_init=10, random_state=self.random_state).fit(
            X[list(self.cluster_cols)].to_numpy()
        )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        comps = self.pca_.transform(self._normalise(X))
        for i in range(self.n_components):
            X[f"pca_{i + 1}"] = comps[:, i]
        clusters = self.kmeans_.predict(X[list(self.cluster_cols)].to_numpy())
        for k in range(self.n_clusters):
            X[f"cluster_{k}"] = (clusters == k).astype(int)
        return X

    def get_feature_names_out(self, input_features=None):
        base = list(input_features) if input_features is not None else []
        return (
            base + [f"pca_{i + 1}" for i in range(self.n_components)] + [f"cluster_{k}" for k in range(self.n_clusters)]
        )


class ColumnSelector(BaseEstimator, TransformerMixin):
    """Selects a named feature set; keeps the pipeline input a DataFrame until here."""

    def __init__(self, columns=None):
        self.columns = columns

    def fit(self, X, y=None):
        return self

    def transform(self, X: pd.DataFrame):
        return X[list(self.columns)].to_numpy(dtype=float)
