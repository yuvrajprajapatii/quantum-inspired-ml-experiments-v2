"""Classical phase features, TT-SVD prototypes and an optional small forest."""
import warnings

import numpy as np
from scipy.special import softmax
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data

from src.core.tensor_operations import (
    padded_shape, positive_int, tt_approximation, unit_interval, unit_rows,
)


def phase_features(X):
    """Normalize each observation and append unit directions of adjacent pairs."""
    normalized = unit_rows(X)
    pairs = normalized[:, :2 * (X.shape[1] // 2)].reshape(len(X), -1, 2)
    length = np.linalg.norm(pairs, axis=2, keepdims=True)
    directions = np.divide(pairs, length, out=np.zeros_like(pairs), where=length > 0)
    return np.column_stack((normalized, directions[:, :, 0], directions[:, :, 1]))


class EnhancedTensorNetworkClassifier(ClassifierMixin, BaseEstimator):
    """Mix cosine-based prototype scores and forest probabilities.

    bond_dimension=None uses dense prototypes. tensor_weight=0 isolates the
    same forest on the same input map. Scores are normalized, uncalibrated.
    """

    def __init__(self, bond_dimension=8, pca_components=None, hybrid_mode=True,
                 classical_fallback=True, random_state=42, tensor_weight=0.3):
        self.bond_dimension = bond_dimension
        self.pca_components = pca_components
        self.hybrid_mode = hybrid_mode
        self.classical_fallback = classical_fallback
        self.random_state = random_state
        self.tensor_weight = tensor_weight

    def _map(self, X):
        scaled = self.scaler_.transform(X)
        if self.pca_ is not None:
            scaled = self.pca_.transform(scaled)
        return phase_features(scaled)

    def fit(self, X, y):
        X, y = validate_data(self, X, y, dtype=float)
        check_classification_targets(y)
        weight = unit_interval(self.tensor_weight, "tensor_weight")
        if self.bond_dimension is not None:
            positive_int(self.bond_dimension, "bond_dimension")
        if self.pca_components is not None:
            k = positive_int(self.pca_components, "pca_components")
            if k > min(X.shape):
                raise ValueError("pca_components exceeds the smaller training dimension")
        self.classes_ = np.unique(y)
        self.scaler_ = StandardScaler().fit(X)
        self.pca_ = None
        if self.pca_components is not None:
            self.pca_ = PCA(n_components=k, random_state=self.random_state)
            self.pca_.fit(self.scaler_.transform(X))
        mapped = self._map(X)
        self.tensor_shape_ = padded_shape(mapped.shape[1], 3)
        self.tensor_weight_ = weight if self.hybrid_mode else 1.0
        self.classical_model_ = None
        self.prototypes_ = None
        self.fallback_used_ = False
        if self.tensor_weight_ < 1:
            self.classical_model_ = RandomForestClassifier(
                n_estimators=10, max_depth=5, random_state=self.random_state, n_jobs=1
            ).fit(mapped, y)
        if self.tensor_weight_ > 0:
            try:
                centers = [tt_approximation(mapped[y == c].mean(axis=0),
                                            self.tensor_shape_, self.bond_dimension)
                           for c in self.classes_]
                self.prototypes_ = unit_rows(np.stack(centers))
            except np.linalg.LinAlgError:
                if not self.classical_fallback or self.classical_model_ is None:
                    raise
                warnings.warn("TT-SVD failed. Using the forest only.", RuntimeWarning)
                self.fallback_used_ = True
                self.tensor_weight_ = 0.0
        self.n_mapped_features_ = mapped.shape[1]
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "n_mapped_features_")
        mapped = self._map(validate_data(self, X, dtype=float, reset=False))
        weight = self.tensor_weight_
        if weight == 0:
            return self.classical_model_.predict_proba(mapped)
        scores = unit_rows(mapped) @ self.prototypes_.T
        proto = softmax(scores, axis=1)
        if weight == 1:
            return proto
        return weight * proto + (1 - weight) * self.classical_model_.predict_proba(mapped)

    def predict(self, X):
        probabilities = self.predict_proba(X)
        return self.classes_[probabilities.argmax(axis=1)]
