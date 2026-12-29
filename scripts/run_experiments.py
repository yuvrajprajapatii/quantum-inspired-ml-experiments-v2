"""Evaluate all classifiers on shared stratified splits, fitting preprocessing inside each fold."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
import scipy
import sklearn
from sklearn.datasets import load_digits, load_wine, make_classification
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_X_y
from threadpoolctl import threadpool_limits

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.algorithms.enhanced_tensor_network_classifier import EnhancedTensorNetworkClassifier
from src.algorithms.quantum_inspired_dimensionality_reduction import QuantumInspiredDimensionalityReduction
from src.algorithms.simplified_quantum_inspired_ml import HybridQuantumClassifier
from src.algorithms.tensor_network_classifier_v1 import SimpleTensorNetworkClassifier
from src.core.tensor_operations import positive_int


def load_data(name, seed):
    if name == "wine":
        return load_wine(return_X_y=True)
    if name == "digits":
        return load_digits(return_X_y=True)
    if name == "synthetic_2000d":
        return make_classification(n_samples=1000, n_features=2000, n_informative=40,
                                   n_redundant=10, n_classes=2, random_state=seed)
    path = Path(name)
    if path.suffix.lower() != ".npz":
        raise ValueError("choose wine, digits, synthetic_2000d, or a local .npz containing X and y")
    with np.load(path, allow_pickle=False) as data:
        if not {"X", "y"} <= set(data.files):
            raise ValueError("the archive must contain X and y")
        return data["X"], data["y"]


def models(seed, width):
    """Keep the forest inside each ablation identical to its matched control."""
    def forest(trees, depth=None):
        return RandomForestClassifier(n_estimators=trees, max_depth=depth,
                                      random_state=seed, n_jobs=1)

    def enhanced(rank, weight):
        return EnhancedTensorNetworkClassifier(
            bond_dimension=rank, tensor_weight=weight, classical_fallback=False, random_state=seed
        )

    return {
        "rf100": forest(100),
        "rf10_depth5": forest(10, 5),
        "svm_raw": SVC(),
        "svm_scaled": make_pipeline(StandardScaler(), SVC()),
        "centroid_raw": SimpleTensorNetworkClassifier(bond_dim=None),
        "centroid_scaled": make_pipeline(StandardScaler(), SimpleTensorNetworkClassifier(bond_dim=None)),
        "tnc_v1_scaled_rank2": make_pipeline(StandardScaler(), SimpleTensorNetworkClassifier(bond_dim=2)),
        "phase_rf10": enhanced(None, 0),
        "phase_dense_only": enhanced(None, 1),
        "phase_tt2_only": enhanced(2, 1),
        "enhanced_dense": enhanced(None, 0.3),
        "enhanced_tt2": enhanced(2, 0.3),
        "hybrid_qi": HybridQuantumClassifier(random_state=seed),
        "pca_rf50": make_pipeline(StandardScaler(), PCA(n_components=width, random_state=seed), forest(50)),
        "qidr_rf50": make_pipeline(QuantumInspiredDimensionalityReduction(
            n_components=width, bond_dimension=4, random_state=seed), forest(50)),
    }


def _fingerprint(X, y):
    digest = sha256()
    for a in (X, y):
        digest.update(str((a.dtype.str, a.shape)).encode())
        digest.update(a.tobytes(order="C"))
    return digest.hexdigest()


def summarize(rows):
    summary = {}
    for name in sorted({r["model"] for r in rows}):
        subset = [r for r in rows if r["model"] == name]
        stats = {"runs": len(subset)}
        for key in ("accuracy", "balanced_accuracy", "fit_seconds", "predict_batch_seconds"):
            values = [r[key] for r in subset]
            stats[key] = {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1))}
        summary[name] = stats
    return summary


def benchmark(dataset="wine", splits=3, repeats=1, seed=42):
    X, y = check_X_y(*load_data(dataset, seed), dtype=float)
    check_classification_targets(y)
    labels, counts = np.unique(y, return_counts=True)
    if len(labels) < 2 or not 2 <= splits <= min(counts):
        raise ValueError("need at least two classes and 2 <= splits <= the smallest class count")
    positive_int(repeats, "repeats")
    positive_int(splits, "splits")
    cv = RepeatedStratifiedKFold(n_splits=splits, n_repeats=repeats, random_state=seed)
    # A shared target works even when the training fold has fewer rows than columns.
    min_train = len(y) - (len(y) + splits - 1) // splits
    width = min(50, max(1, X.shape[1] // 2), min_train)
    folds, rows = [], []
    with threadpool_limits(limits=1):
        for index, (train, test) in enumerate(cv.split(X, y)):
            x_train, x_test = X[train], X[test]
            y_train, y_test = y[train], y[test]
            model_seed = seed + index
            folds.append(dict(id=index, repeat=index // splits, fold=index % splits,
                              model_seed=model_seed, test_indices=test.tolist()))
            candidates = models(model_seed, width)
            # Vary execution order to reduce systematic first-run bias.
            for name in np.random.default_rng(model_seed).permutation(list(candidates)).tolist():
                estimator = candidates[name]
                start = perf_counter()
                estimator.fit(x_train, y_train)
                trained = perf_counter()
                predictions = estimator.predict(x_test)
                finished = perf_counter()
                rows.append(dict(
                    split_id=index, model=name, test_size=len(test),
                    accuracy=float(accuracy_score(y_test, predictions)),
                    balanced_accuracy=float(balanced_accuracy_score(y_test, predictions)),
                    fit_seconds=trained - start, predict_batch_seconds=finished - trained,
                ))
    return dict(
        dataset=Path(dataset).name, shape=list(X.shape), data_sha256=_fingerprint(X, y),
        class_counts=counts.tolist(), splits=splits, repeats=repeats, seed=seed,
        reduction_width=width, threads=1,
        environment=dict(python=platform.python_version(), system=platform.system(),
                         machine=platform.machine(), numpy=np.__version__,
                         scipy=scipy.__version__, sklearn=sklearn.__version__),
        folds=folds, results=rows, summary=summarize(rows),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="wine", help="wine, digits, synthetic_2000d, or an NPZ path")
    parser.add_argument("--splits", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = benchmark(args.dataset, args.splits, args.repeats, args.seed)
    filename = f"{Path(args.dataset).stem}_{args.splits}x{args.repeats}_seed{args.seed}.json"
    path = args.output or Path("results/runs") / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{report['dataset']}  {report['shape']}  {args.splits} folds x {args.repeats} repeats")
    print(f"{'model':23} {'accuracy':>9} {'fit ms':>10} {'batch ms':>10}")
    for name, values in report["summary"].items():
        print(f"{name:23} {values['accuracy']['mean']:9.2%} "
              f"{values['fit_seconds']['mean'] * 1000:10.2f} "
              f"{values['predict_batch_seconds']['mean'] * 1000:10.2f}")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
