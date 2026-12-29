"""Bounded classical population search. Larger objective values are better."""
from math import isfinite, sqrt
from numbers import Real

import numpy as np

from src.core.tensor_operations import positive_int


def _limits(bounds, dimensions):
    limits = np.asarray(bounds, dtype=float)
    if limits.shape == (2,):
        limits = np.tile(limits, (dimensions, 1))
    if limits.shape != (dimensions, 2) or not np.isfinite(limits).all():
        raise ValueError("provide one finite (low, high) pair or one pair per dimension")
    low, high = limits.T
    if np.any(low >= high) or not np.isfinite(high - low).all():
        raise ValueError("each dimension requires a finite, positive span")
    return low, high


class AmplitudeAmplificationSearch:
    """Resample top-scoring points, perturb them and keep some uniform exploration."""

    def __init__(self, random_state=42):
        self.random_state = random_state

    def search(self, target_function, dimensions, bounds=(-5, 5),
               population_size=100, max_iterations=None, tolerance=1e-6):
        """Maximize a deterministic scalar objective. Set tolerance=0 for a fixed budget."""
        d = positive_int(dimensions, "dimensions")
        n = positive_int(population_size, "population_size")
        if n < 2:
            raise ValueError("population_size must be at least two")
        if max_iterations is None:
            max_iterations = int(sqrt(n * d))  # Historical default budget heuristic.
        steps = positive_int(max_iterations, "max_iterations")
        if not isinstance(tolerance, Real) or not isfinite(tolerance) or tolerance < 0:
            raise ValueError("tolerance must be finite and nonnegative")
        low, high = _limits(bounds, d)
        rng = np.random.default_rng(self.random_state)
        population = rng.uniform(low, high, size=(n, d))
        best_value = -np.inf
        best_solution = None
        history = []
        for step in range(steps):
            values = np.asarray([target_function(point.copy()) for point in population], dtype=float)
            if values.shape != (n,) or not np.isfinite(values).all():
                raise ValueError("the objective must return one finite scalar per point")
            winner = values.argmax()
            if values[winner] > best_value:
                best_value = float(values[winner])
                best_solution = population[winner].copy()
            history.append(best_value)
            if step + 1 == steps or (step >= 10 and history[-1] - history[-11] < tolerance):
                break

            # Rank already-computed scores. Track the champion outside the population.
            elite_count = max(1, n // 4)
            elite = population[np.argpartition(-values, elite_count - 1)[:elite_count]]
            explore = max(1, n // 10)
            parents = elite[rng.integers(elite_count, size=n - explore)]
            parents[0] = best_solution
            scale = (high - low) * 0.1 * (0.01 ** ((step + 1) / steps))
            offspring = parents + rng.normal(size=parents.shape) * scale
            # Fold points back across the boundaries instead of accumulating clipped duplicates.
            span = high - low
            population[:n - explore] = high - np.abs((offspring - low) % (2 * span) - span)
            np.clip(population, low, high, out=population)
            population[n - explore:] = rng.uniform(low, high, size=(explore, d))

        self.current_best = best_value
        return {
            "best_solution": best_solution,
            "best_value": best_value,
            "iterations": len(history),
            "evaluations": len(history) * n,
            "convergence_history": history,
        }
