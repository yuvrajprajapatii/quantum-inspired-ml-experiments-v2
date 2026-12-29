"""Grouped, two-mode higher-order SVD with a fixed output budget."""
from math import ceil, prod

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted, validate_data

from src.core.tensor_operations import padded_shape, positive_int, unit_interval, unit_rows


def _groups(X, count, mode):
    """Cover every input. Global windows overlap, adaptive groups share no columns."""
    widths = [len(block) for block in np.array_split(np.arange(X.shape[1]), count)]
    if mode == "adaptive":
        # Compute one row of the absolute correlation matrix at a time.
        columns = unit_rows(X.T)
        available = np.ones(len(columns), dtype=bool)
        for width in widths:
            anchor = np.flatnonzero(available)[0]
            similarity = np.abs(columns @ columns[anchor])
            similarity[~available] = -1
            similarity[anchor] = 2
            group = np.argsort(-similarity, kind="stable")[:width]
            available[group] = False
            yield group
        return
    start = 0
    for width in widths:
        extra = max(1, width // 2) if mode == "global" else 0
        stop = start + width
        yield np.arange(max(0, start - extra), min(X.shape[1], stop + extra))
        start = stop


def _projection(X, slots, bond):
    """Fit separable directions to training variation, then cache a linear map."""
    width = X.shape[1]
    if slots == width:
        return np.eye(width)
    rows, cols = padded_shape(width, 2)
    block = np.pad(X, ((0, 0), (0, rows * cols - width))).reshape(-1, rows, cols)
    # Sum outer products across samples. The standardized sample mean is near zero.
    row_gram = np.einsum("nij,nkj->ik", block, block)
    col_gram = np.einsum("nij,nik->jk", block, block)
    row_basis = np.linalg.eigh(row_gram)[1][:, -bond:]
    col_basis = np.linalg.eigh(col_gram)[1][:, -bond:]
    # Score candidate coordinates without forming a width-by-width Kronecker matrix.
    coords = row_basis.T @ block @ col_basis
    variance = coords.var(axis=0).ravel()
    keep = np.argsort(-variance, kind="stable")[:slots]
    i, j = np.unravel_index(keep, coords.shape[1:])
    directions = np.einsum("ik,jk->ijk", row_basis[:, i], col_basis[:, j])
    return directions.reshape(prod((rows, cols)), slots)[:width].copy()


class QuantumInspiredDimensionalityReduction(TransformerMixin, BaseEstimator):
    """Project groups of standardized columns to exactly n_components outputs.

    Set n_components=None to use ceil(compression_ratio * n_features).
    The computation is deterministic. random_state remains for API compatibility.
    """

    def __init__(self, n_components=50, bond_dimension=4, entanglement_mode="local",
                 compression_ratio=0.1, random_state=42):
        self.n_components = n_components
        self.bond_dimension = bond_dimension
        self.entanglement_mode = entanglement_mode
        self.compression_ratio = compression_ratio
        self.random_state = random_state

    def fit(self, X, y=None):
        X = validate_data(self, X, dtype=float, ensure_min_samples=2)
        if self.entanglement_mode not in ("local", "global", "adaptive"):
            raise ValueError("entanglement_mode must be local, global or adaptive")
        bond = positive_int(self.bond_dimension, "bond_dimension")
        if self.n_components is None:
            ratio = unit_interval(self.compression_ratio, "compression_ratio")
            if ratio == 0:
                raise ValueError("compression_ratio must be positive")
            k = ceil(X.shape[1] * ratio)
        else:
            k = positive_int(self.n_components, "n_components")
        if k > X.shape[1]:
            raise ValueError("n_components cannot exceed the input width")
        self.scaler_ = StandardScaler()
        scaled = self.scaler_.fit_transform(X)
        # Every group gets at most 'bond' slots and at least as many input columns.
        count = ceil(k / bond)
        groups = list(_groups(scaled, count, self.entanglement_mode))
        slots = [len(part) for part in np.array_split(np.arange(k), count)]
        self.entanglement_groups_ = groups
        self.group_decompositions_ = [
            _projection(scaled[:, group], size, bond)
            for group, size in zip(groups, slots, strict=True)
        ]
        self.output_dim_ = k
        return self

    def transform(self, X):
        check_is_fitted(self, "output_dim_")
        scaled = self.scaler_.transform(validate_data(self, X, reset=False, dtype=float))
        return np.hstack([
            scaled[:, group] @ basis
            for group, basis in zip(self.entanglement_groups_, self.group_decompositions_, strict=True)
        ])
