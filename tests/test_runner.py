"""Exercise real data loading, fold boundaries and benchmark output."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from numpy.testing import assert_array_equal

from scripts.audit_metrics import smallest_denominator
from scripts.run_experiments import benchmark, load_data, models, summarize
from scripts.run_search import compare


class ExperimentTests(unittest.TestCase):
    def test_run_every_model_on_same_folds(self):
        report = benchmark(splits=2, repeats=1)
        self.assertEqual(set(report["summary"]), set(models(42, 6)))
        self.assertEqual(len(report["results"]), 2 * len(report["summary"]))
        indices = [i for split in report["folds"] for i in split["test_indices"]]
        self.assertEqual(sorted(indices), list(range(178)))
        for split in report["folds"]:
            rows = [r for r in report["results"] if r["split_id"] == split["id"]]
            self.assertEqual({r["model"] for r in rows}, set(report["summary"]))
            for row in rows:
                self.assertEqual(row["test_size"], len(split["test_indices"]))
                self.assertTrue(0 <= row["accuracy"] <= 1)
                self.assertTrue(0 <= row["balanced_accuracy"] <= 1)
                self.assertGreater(row["fit_seconds"], 0)
                self.assertGreater(row["predict_batch_seconds"], 0)
        parsed = json.loads(json.dumps(report, allow_nan=False))
        self.assertEqual(summarize(parsed["results"]), parsed["summary"])

    def test_load_local_npz_and_reject_pickled_labels(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "tiny.npz"
            X, y = np.eye(3), np.arange(3)
            np.savez(path, X=X, y=y)
            data, labels = load_data(str(path), 42)
            assert_array_equal((data - X), np.zeros_like(X))
            assert_array_equal(labels, y)
            np.savez(path, X=X, y=y.astype(object))
            with self.assertRaises(ValueError):
                load_data(str(path), 42)
            np.savez(path, X=X)
            with self.assertRaises(ValueError):
                load_data(str(path), 42)

    def test_invalid_cv(self):
        for splits, repeats in ((1, 2), (100, 1), (3, 0)):
            with self.assertRaises(ValueError):
                benchmark(splits=splits, repeats=repeats)

    def test_historical_denominator_check(self):
        self.assertEqual(smallest_denominator([56 / 60, 59 / 60, 1]), 60)
        self.assertIsNone(smallest_denominator([59 / 60], 12))

    def test_equal_search_budgets(self):
        rows = compare(dimensions=3, population=12, steps=4, repeats=2)
        self.assertEqual(len(rows), 6)
        self.assertTrue(all(r["calls_per_method"] == 48 for r in rows))
        self.assertEqual(rows, compare(dimensions=3, population=12, steps=4, repeats=2))
