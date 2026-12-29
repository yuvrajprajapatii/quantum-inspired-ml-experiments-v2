"""Training-only sampling, real random projections and a two-forest blend."""
from time import perf_counter

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data

from src.core.tensor_operations import positive_int, unit_interval


class QuantumInspiredSampler(BaseEstimator):
    """Use fit_resample on training folds. transform scales all incoming rows.

    Sampling changes row counts, so this is intentionally a sampler, not a
    standard sklearn Pipeline transformer. A supervised draw reserves one
    observation per class before filling the remaining weighted sample.
    """

    def __init__(self, n_samples_fraction=0.5, n_iterations=5, random_state=42):
        self.n_samples_fraction = n_samples_fraction
        self.n_iterations = n_iterations
        self.random_state = random_state

    def fit(self, X, y=None):
        if y is None:
            X = validate_data(self, X, dtype=float)
        else:
            X, y = validate_data(self, X, y, dtype=float)
            check_classification_targets(y)
        fraction = unit_interval(self.n_samples_fraction, "n_samples_fraction")
        if fraction == 0:
            raise ValueError("n_samples_fraction must be positive")
        n = len(X)
        target = max(1, int(n * fraction))
        labels = [] if y is None else np.unique(y)
        if target < len(labels):
            raise ValueError("requested sample is too small to represent every class")
        rng = np.random.default_rng(self.random_state)
        self.scaler_ = StandardScaler()
        scaled = self.scaler_.fit_transform(X)
        weights = np.full(n, 1 / n)
        for _ in range(positive_int(self.n_iterations, "n_iterations")):
            center = weights @ scaled
            distances = np.linalg.norm(scaled - center, axis=1)
            far = distances > np.median(distances)
            if not far.any():
                break
            weights[far] *= min(np.sqrt(n / far.sum()), 2.0)
            weights = np.maximum(weights, np.finfo(float).eps)
            weights /= weights.sum()
        reserved = [rng.choice(np.flatnonzero(y == c)) for c in labels]
        weights[reserved] = 0
        remaining = target - len(reserved)
        indices = np.array(reserved, dtype=int)
        if remaining:
            extra = rng.choice(n, remaining, replace=False, p=weights / weights.sum())
            indices = np.concatenate((indices, extra))
        self.selected_indices_ = rng.permutation(indices)
        return self

    def transform(self, X):
        """Scale any batch without using the training row indices."""
        check_is_fitted(self, "selected_indices_")
        return self.scaler_.transform(validate_data(self, X, reset=False, dtype=float))

    def fit_resample(self, X, y=None):
        self.fit(X, y)
        idx = self.selected_indices_
        return self.transform(X)[idx], None if y is None else np.asarray(y)[idx]

    def fit_transform(self, X, y=None):
        """Historical tuple-returning API. Prefer fit_resample for new code."""
        return self.fit_resample(X, y)


class QuantumInspiredDimensionalityReducer(TransformerMixin, BaseEstimator):
    """Standardization and a random orthonormal projection with planar rotations."""

    def __init__(self, n_components=50, superposition_layers=3, random_state=42):
        self.n_components = n_components
        self.superposition_layers = superposition_layers
        self.random_state = random_state

    def fit(self, X, y=None):
        X = validate_data(self, X, dtype=float)
        k = positive_int(self.n_components, "n_components")
        if k > X.shape[1]:
            raise ValueError("n_components cannot exceed the input width")
        layers = self.superposition_layers
        if isinstance(layers, bool) or not isinstance(layers, (int, np.integer)) or layers < 0:
            raise ValueError("superposition_layers must be a nonnegative integer")
        self.scaler_ = StandardScaler().fit(X)
        rng = np.random.default_rng(self.random_state)
        basis = np.linalg.qr(rng.standard_normal((X.shape[1], k)), mode="reduced")[0]
        for _ in range(layers):
            order = rng.permutation(k)[:2 * (k // 2)]
            a, b = order[::2], order[1::2]
            theta = rng.uniform(-np.pi, np.pi, size=len(a))
            u, v = basis[:, a], basis[:, b]
            basis[:, a] = u * np.cos(theta) - v * np.sin(theta)
            basis[:, b] = u * np.sin(theta) + v * np.cos(theta)
        self.transformation_matrix_ = basis
        return self

    def transform(self, X):
        check_is_fitted(self, "transformation_matrix_")
        X = validate_data(self, X, reset=False, dtype=float)
        return self.scaler_.transform(X) @ self.transformation_matrix_


class HybridQuantumClassifier(ClassifierMixin, BaseEstimator):
    """Combine a forest on preprocessed rows and a smaller forest on raw data."""

    def __init__(self, use_qi_sampling=True, use_qi_reduction=True,
                 classical_weight=0.3, random_state=42):
        self.use_qi_sampling = use_qi_sampling
        self.use_qi_reduction = use_qi_reduction
        self.classical_weight = classical_weight
        self.random_state = random_state

    def fit(self, X, y):
        X, y = validate_data(self, X, y, dtype=float)
        check_classification_targets(y)
        self.weight_ = unit_interval(self.classical_weight, "classical_weight")
        self.classes_ = np.unique(y)
        self.sampler_ = self.reducer_ = None
        selected, labels = X, y
        start = perf_counter()
        if self.use_qi_sampling and len(X) > 100:
            self.sampler_ = QuantumInspiredSampler(0.7, random_state=self.random_state)
            selected, labels = self.sampler_.fit_resample(X, y)
        if self.use_qi_reduction and X.shape[1] > 50:
            self.reducer_ = QuantumInspiredDimensionalityReducer(
                min(50, X.shape[1] // 2), random_state=self.random_state
            )
            selected = self.reducer_.fit_transform(selected)
        self.preprocessing_time_ = perf_counter() - start
        start = perf_counter()
        self.qi_model_ = RandomForestClassifier(
            n_estimators=20, max_depth=10, random_state=self.random_state, n_jobs=1
        ).fit(selected, labels)
        self.classical_model_ = RandomForestClassifier(
            n_estimators=10, max_depth=5, random_state=self.random_state, n_jobs=1
        ).fit(X, y)
        self.training_time_ = perf_counter() - start
        # Both sklearn forests sort their labels. The sampler retains every class.
        for model in (self.qi_model_, self.classical_model_):
            if not np.array_equal(model.classes_, self.classes_):
                raise RuntimeError("forest class columns do not match training labels")
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "classical_model_")
        X = validate_data(self, X, reset=False, dtype=float)
        processed = self.sampler_.transform(X) if self.sampler_ is not None else X
        if self.reducer_ is not None:
            processed = self.reducer_.transform(processed)
        return ((1 - self.weight_) * self.qi_model_.predict_proba(processed)
                + self.weight_ * self.classical_model_.predict_proba(X))

    def predict(self, X):
        probabilities = self.predict_proba(X)
        return self.classes_[probabilities.argmax(axis=1)]
