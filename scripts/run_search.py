"""Compare search heuristics under identical objective-call budgets."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.algorithms.amplitude_amplification_search import AmplitudeAmplificationSearch
from src.core.tensor_operations import positive_int


def sphere(x):
    return -np.sum(x**2)


def rastrigin(x):
    return -(10 * len(x) + np.sum(x**2 - 10 * np.cos(2 * np.pi * x)))


def rosenbrock(x):
    return -np.sum(100 * (x[1:] - x[:-1]**2)**2 + (1 - x[:-1])**2)


def compare(dimensions=10, population=40, steps=30, repeats=5, seed=42):
    if dimensions < 2:
        raise ValueError("Rosenbrock needs at least two dimensions")
    rows = []
    for function in (sphere, rastrigin, rosenbrock):
        for run in range(positive_int(repeats, "repeats")):
            trial_seed = seed + run
            result = AmplitudeAmplificationSearch(trial_seed).search(
                function, dimensions, population_size=population, max_iterations=steps, tolerance=0
            )
            # The same seed gives both methods the same initial population.
            rng = np.random.default_rng(trial_seed)
            calls = result["evaluations"]
            random_best = max(function(rng.uniform(-5, 5, dimensions)) for _ in range(calls))
            rows.append(dict(function=function.__name__, seed=trial_seed, dimensions=dimensions,
                             population=population, steps=steps, calls_per_method=calls,
                             search=result["best_value"], random_search=float(random_best)))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dimensions", type=int, default=10)
    parser.add_argument("--population", type=int, default=40)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("results/runs/search.json"))
    args = parser.parse_args()
    rows = compare(args.dimensions, args.population, args.steps, args.repeats, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for name in sorted({row["function"] for row in rows}):
        group = [row for row in rows if row["function"] == name]
        means = [np.mean([row[k] for row in group]) for k in ("search", "random_search")]
        print(f"{name:12} mean best {means[0]:.4g}   random {means[1]:.4g}")
    print(f"{rows[0]['calls_per_method']} evaluations per method per trial. Saved {args.output}")


if __name__ == "__main__":
    main()
