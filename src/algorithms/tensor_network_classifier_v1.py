"""Cosine classifier with one tensor-train approximation per class mean."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data

from src.core.tensor_operations import padded_shape, tt_approximation, unit_rows


class SimpleTensorNetworkClassifier(ClassifierMixin, BaseEstimator):
    """Set bond_dim=None for dense centroids. Scale externally when appropriate."""

    def __init__(self, bond_dim=4, n_tensor_dims=3):
        self.bond_dim = bond_dim
        self.n_tensor_dims = n_tensor_dims

    def fit(self, X, y):
        X, y = validate_data(self, X, y, dtype=float)
        check_classification_targets(y)
        self.classes_ = np.unique(y)
        self.tensor_shape_ = padded_shape(X.shape[1], self.n_tensor_dims)
        self.class_templates_ = {
            label: tt_approximation(X[y == label].mean(axis=0), self.tensor_shape_, self.bond_dim)
            for label in self.classes_
        }
        self.centroids_ = unit_rows(np.stack(list(self.class_templates_.values())))
        return self

    def predict(self, X):
        check_is_fitted(self, "centroids_")
        X = validate_data(self, X, reset=False, dtype=float)
        similarities = unit_rows(X) @ self.centroids_.T
        return self.classes_[similarities.argmax(axis=1)]


# Preserve the historical import names in this module.
EnhancedTNC = TensorNetworkClassifier = SimpleTensorNetworkClassifier
