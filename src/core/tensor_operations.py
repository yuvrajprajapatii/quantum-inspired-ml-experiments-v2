"""Tensor helpers. The learning models use real arrays and the NumPy backend."""
from math import isqrt, prod
from numbers import Integral, Real

import numpy as np


def positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def unit_interval(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be in [0, 1]")
    return float(value)


class TensorOperations:
    @staticmethod
    def validate_tensor(tensor, name="tensor", min_ndim=None, max_ndim=None):
        if not isinstance(tensor, np.ndarray):
            raise TypeError(f"{name} must be a numpy array")
        if min_ndim is not None and tensor.ndim < min_ndim:
            raise ValueError(f"{name} needs at least {min_ndim} dimensions")
        if max_ndim is not None and tensor.ndim > max_ndim:
            raise ValueError(f"{name} needs at most {max_ndim} dimensions")

    @staticmethod
    def safe_reshape(tensor, target_shape, name="tensor"):
        """Allow NumPy's single inferred dimension and add context on failure."""
        TensorOperations.validate_tensor(tensor, name)
        if any(d < -1 for d in target_shape):
            raise ValueError("only -1 can stand for an inferred dimension")
        try:
            return tensor.reshape(target_shape)
        except ValueError as exc:
            raise ValueError(f"cannot reshape {name} from {tensor.shape} to {target_shape}") from exc

    @staticmethod
    def compute_svd(matrix, bond_dim=None, full_matrices=False):
        """Return U, s, V. Reconstruct reduced factors as (U * s) @ V.conj().T."""
        TensorOperations.validate_tensor(matrix, "matrix", 2, 2)
        if matrix.size == 0 or not np.isfinite(matrix).all():
            raise ValueError("SVD requires a nonempty finite matrix")
        if bond_dim is not None:
            bond_dim = positive_int(bond_dim, "bond_dim")
        u, s, vh = np.linalg.svd(matrix, full_matrices=full_matrices and bond_dim is None)
        if bond_dim is not None:
            u, s, vh = u[:, :bond_dim], s[:bond_dim], vh[:bond_dim]
        return u, s, vh.conj().T

    @staticmethod
    def factorize_dimensions(d, n_factors=3, balance=True):
        """Exact factorization, greedily distributing large prime factors."""
        d = positive_int(d, "d")
        count = positive_int(n_factors, "n_factors")
        primes = []
        p = 2
        while p <= isqrt(d):
            while d % p == 0:
                primes.append(p)
                d //= p
            p += 1
        if d > 1:
            primes.append(d)
        factors = [1] * count
        for prime in reversed(primes):
            factors[factors.index(min(factors))] *= prime
        return sorted(factors) if balance else factors


safe_reshape = TensorOperations.safe_reshape
compute_svd = TensorOperations.compute_svd
factorize_dimensions = TensorOperations.factorize_dimensions


def padded_shape(width, order):
    """Choose near-balanced sides with room for every feature, including primes."""
    remaining = positive_int(width, "width")
    order = positive_int(order, "order")
    if order > 32:
        raise ValueError("order must be at most 32")
    shape = []
    for modes in range(order, 1, -1):
        side = max(1, round(remaining ** (1 / modes)))
        shape.append(side)
        remaining = (remaining + side - 1) // side
    return (*shape, remaining)


def tt_approximation(vector, shape, bond_dim):
    """TT-SVD followed by one dense reconstruction for batched prototype scoring.

    Returns the unpadded vector. None is the no-decomposition control.
    """
    if vector.ndim != 1 or prod(shape) < vector.size:
        raise ValueError("expected a vector that fits the tensor shape")
    if bond_dim is None:
        return vector.copy()
    rank = positive_int(bond_dim, "bond_dim")
    rest = np.pad(vector, (0, prod(shape) - vector.size))
    cores = []
    left = 1
    for side in shape[:-1]:
        u, s, v = compute_svd(rest.reshape(left * side, -1), rank)
        cores.append(u.reshape(left, side, len(s)))
        rest = s[:, None] * v.conj().T
        left = len(s)
    result = rest.reshape(left, shape[-1], 1)
    for core in reversed(cores):
        result = np.tensordot(core, result, axes=(-1, 0))
    return result.ravel()[:vector.size].copy()


def unit_rows(X):
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return np.divide(X, norms, out=np.zeros_like(X, dtype=float), where=norms > 0)
