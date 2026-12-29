"""Regression coverage for the original failure cases and estimator contracts."""
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.base import clone, is_classifier
from sklearn.datasets import load_wine
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.algorithms.amplitude_amplification_search import AmplitudeAmplificationSearch
from src.algorithms.enhanced_tensor_network_classifier import EnhancedTensorNetworkClassifier, phase_features
from src.algorithms.quantum_inspired_dimensionality_reduction import QuantumInspiredDimensionalityReduction
from src.algorithms.simplified_quantum_inspired_ml import (
    HybridQuantumClassifier, QuantumInspiredDimensionalityReducer, QuantumInspiredSampler,
)
from src.algorithms.tensor_network_classifier_v1 import SimpleTensorNetworkClassifier
from src.core.tensor_operations import (
    compute_svd, factorize_dimensions, padded_shape, safe_reshape, tt_approximation,
)


class TensorTests(unittest.TestCase):
    def test_exact_and_padded_shapes(self):
        for width in (1, 2, 13, 64, 101, 784, 2000):
            for order in (1, 2, 3, 5):
                exact = factorize_dimensions(width, order)
                self.assertEqual(len(exact), order)
                self.assertEqual(np.prod(exact), width)
                self.assertGreaterEqual(np.prod(padded_shape(width, order)), width)
        self.assertEqual(safe_reshape(np.arange(6), (-1, 2)).shape, (3, 2))
        with self.assertRaises(ValueError):
            safe_reshape(np.arange(7), (2, 3))

    def test_rank_and_input_validation(self):
        for rank in (0, -1, False, 1.5):
            with self.assertRaises(ValueError):
                factorize_dimensions(13, rank)
            with self.assertRaises(ValueError):
                compute_svd(np.eye(2), rank)
        for matrix in (np.empty((0, 1)), np.ones(2), np.array([[np.nan]])):
            with self.assertRaises(ValueError):
                compute_svd(matrix)

    def test_svd_complex_reconstruction(self):
        matrix = np.array([[2 + 1j, 4, 0], [1, -3j, 2]])
        u, s, v = compute_svd(matrix)
        assert_allclose((u * s) @ v.conj().T, matrix, atol=1e-12)
        self.assertEqual(compute_svd(matrix, 1)[2].shape, (3, 1))

    def test_tt_svd_ranks_change_prototype(self):
        rng = np.random.default_rng(5)
        for size in (1, 13, 64, 101):
            x = rng.normal(size=size)
            shape = padded_shape(size, 3)
            assert_allclose(tt_approximation(x, shape, 100), x, atol=1e-12)
            if size > 1:
                self.assertGreater(np.linalg.norm(x - tt_approximation(x, shape, 1)), 1e-3)


class ClassifierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, cls.T, cls.y, cls.t = train_test_split(
            *load_wine(return_X_y=True), test_size=0.2, random_state=42
        )

    def test_original_split_and_refit(self):
        model = SimpleTensorNetworkClassifier()
        model.fit(self.X, self.y)
        self.assertEqual((model.predict(self.T) == self.t).sum(), 23)
        model.fit(self.X, self.y + 10)
        self.assertGreaterEqual(model.predict(self.T).min(), 10)
        self.assertEqual(len(model.class_templates_), 3)

    def test_classifier_api(self):
        for model in (SimpleTensorNetworkClassifier(), EnhancedTensorNetworkClassifier(),
                      HybridQuantumClassifier()):
            with self.subTest(model=model):
                self.assertTrue(is_classifier(clone(model)))
                with self.assertRaises(NotFittedError):
                    model.predict(self.T)
                model.fit(self.X.tolist(), self.y.astype(str).tolist())
                self.assertEqual(model.predict(self.T[:1]).shape, (1,))
                with self.assertRaises(ValueError):
                    model.predict(self.T[:, :-1])
                if hasattr(model, "predict_proba"):
                    p = model.predict_proba(self.T)
                    self.assertEqual(p.shape, (len(self.t), 3))
                    assert_allclose(p.sum(axis=1), 1)
                    assert_array_equal(model.predict(self.T), model.classes_[p.argmax(axis=1)])

    def test_tensor_predictions_use_actual_rank(self):
        high = EnhancedTensorNetworkClassifier(bond_dimension=None, hybrid_mode=False)
        low = EnhancedTensorNetworkClassifier(bond_dimension=1, hybrid_mode=False)
        p = high.fit(self.X, self.y).predict_proba(self.T)
        q = low.fit(self.X, self.y).predict_proba(self.T)
        self.assertGreater(np.max(np.abs(p - q)), 1e-3)

    def test_matched_ablation_and_one_batch_call(self):
        model = EnhancedTensorNetworkClassifier(bond_dimension=2).fit(self.X, self.y)
        control = EnhancedTensorNetworkClassifier(tensor_weight=0).fit(self.X, self.y)
        pure = EnhancedTensorNetworkClassifier(bond_dimension=2, hybrid_mode=False).fit(self.X, self.y)
        forest = model.classical_model_
        with patch.object(forest, "predict_proba", wraps=forest.predict_proba) as predict:
            actual = model.predict_proba(self.T)
            predict.assert_called_once()
        assert_allclose(actual, 0.7 * control.predict_proba(self.T) + 0.3 * pure.predict_proba(self.T))

    def test_numeric_fallback_is_visible_and_optional(self):
        path = "src.algorithms.enhanced_tensor_network_classifier.tt_approximation"
        with patch(path, side_effect=np.linalg.LinAlgError("SVD failed")):
            with self.assertWarns(RuntimeWarning):
                model = EnhancedTensorNetworkClassifier().fit(self.X, self.y)
            self.assertTrue(model.fallback_used_)
            self.assertEqual(model.tensor_weight_, 0)
            for kwargs in ({"classical_fallback": False}, {"hybrid_mode": False}):
                with self.assertRaises(np.linalg.LinAlgError):
                    EnhancedTensorNetworkClassifier(**kwargs).fit(self.X, self.y)
        with patch(path, side_effect=TypeError("implementation error")):
            with self.assertRaises(TypeError):
                EnhancedTensorNetworkClassifier().fit(self.X, self.y)

    def test_phase_features_and_pca(self):
        for d in (1, 2, 13, 64):
            mapped = phase_features(np.zeros((2, d)))
            self.assertEqual(mapped.shape, (2, d + 2 * (d // 2)))
            self.assertTrue(np.all(mapped == 0))
        model = EnhancedTensorNetworkClassifier(pca_components=5).fit(self.X, self.y)
        self.assertEqual(model.n_mapped_features_, 9)
        assert_allclose(model.predict_proba(self.T[:1]), model.predict_proba(self.T)[:1])
        with self.assertRaises(ValueError):
            EnhancedTensorNetworkClassifier(pca_components=50).fit(self.X, self.y)

    def test_hybrid_replays_training_scaler(self):
        model = HybridQuantumClassifier(classical_weight=0).fit(self.X, self.y)
        scaled = StandardScaler().fit(self.X).transform(self.T)
        assert_allclose(model.predict_proba(self.T), model.qi_model_.predict_proba(scaled))
        self.assertFalse(np.allclose(model.predict_proba(self.T), model.qi_model_.predict_proba(self.T)))

    def test_hybrid_reducer_and_rare_label(self):
        rng = np.random.default_rng(12)
        X = rng.normal(loc=100, size=(130, 65))
        y = np.array(["a"] * 64 + ["b"] * 65 + ["rare"])
        model = HybridQuantumClassifier(classical_weight=0).fit(X, y)
        assert_array_equal(model.qi_model_.classes_, model.classes_)
        new = X[:3]
        z = model.reducer_.transform(model.sampler_.transform(new))
        assert_allclose(model.predict_proba(new), model.qi_model_.predict_proba(z))
        model.fit(X[:70, :5], y[:70])
        self.assertIsNone(model.sampler_)
        self.assertIsNone(model.reducer_)

    def test_invalid_mixing_weights(self):
        with self.assertRaises(ValueError):
            HybridQuantumClassifier(classical_weight=-0.1).fit(self.X, self.y)
        with self.assertRaises(ValueError):
            EnhancedTensorNetworkClassifier(tensor_weight=1.1).fit(self.X, self.y)


class PreprocessingTests(unittest.TestCase):
    def test_sampler_pairs_and_new_rows(self):
        X = np.arange(90).reshape(30, 3)
        y = np.arange(30) % 3
        sampler = QuantumInspiredSampler()
        selected, labels = sampler.fit_resample(X, y.tolist())
        self.assertEqual(len(np.unique(sampler.selected_indices_)), 15)
        self.assertEqual(sampler.transform(X[:2]).shape, (2, 3))
        assert_allclose(selected, sampler.transform(X)[sampler.selected_indices_])
        assert_array_equal(labels, y[sampler.selected_indices_])
        assert_allclose(sampler.fit_transform(X, y)[0], selected)
        self.assertIsNone(sampler.fit_resample(X)[1])

    def test_sampler_input_limits(self):
        X = np.eye(4)
        for fraction in (0, 2, 0.25):
            with self.assertRaises(ValueError):
                QuantumInspiredSampler(fraction).fit(X, [0, 0, 0, 1])
        self.assertEqual(QuantumInspiredSampler(1).fit_resample(X, np.arange(4))[0].shape, (4, 4))

    def test_projection_is_orthonormal(self):
        X = np.eye(13)
        for k in (1, 6, 13):
            reducer = QuantumInspiredDimensionalityReducer(k).fit(X)
            basis = reducer.transformation_matrix_
            assert_allclose(basis.T @ basis, np.eye(k), atol=1e-12)
            self.assertEqual(reducer.transform(X[:2]).shape, (2, k))
        with self.assertRaisesRegex(ValueError, "input width"):
            QuantumInspiredDimensionalityReducer(50).fit(X)

    def test_qidr_shapes_and_batch_invariance(self):
        rng = np.random.default_rng(3)
        for width, k in ((1, 1), (2, 1), (13, 6), (18, 2), (15, 3), (12, 3), (101, 10), (64, 50)):
            X = rng.normal(size=(32, width))
            X[:, 0] = 0
            for mode in ("local", "global", "adaptive"):
                with self.subTest(width=width, k=k, mode=mode):
                    reducer = QuantumInspiredDimensionalityReduction(k, entanglement_mode=mode)
                    z = reducer.fit_transform(X)
                    self.assertEqual(z.shape, (32, k))
                    self.assertEqual(reducer.output_dim_, k)
                    self.assertTrue(np.isfinite(z).all())
                    assert_allclose(z[:1], reducer.transform(X[:1]), atol=1e-12)
                    assert_array_equal(np.unique(np.concatenate(reducer.entanglement_groups_)), np.arange(width))
                    if width > 1:
                        self.assertGreater(z.var(), 0)

    def test_qidr_ratio_and_invalid_parameters(self):
        X = np.eye(13)
        model = QuantumInspiredDimensionalityReduction(None, compression_ratio=0.2)
        self.assertEqual(model.fit_transform(X).shape, (13, 3))
        for kwargs in ({"n_components": 20}, {"n_components": 0}, {"bond_dimension": -1},
                       {"entanglement_mode": "typo"}, {"n_components": None, "compression_ratio": 0}):
            with self.assertRaises(ValueError):
                QuantumInspiredDimensionalityReduction(**kwargs).fit(X)
        with self.assertRaises(ValueError):
            model.transform(np.ones((2, 12)))

    def test_global_rng_unchanged(self):
        state = np.random.get_state()
        try:
            X, y = load_wine(return_X_y=True)
            HybridQuantumClassifier().fit(X, y)
            EnhancedTensorNetworkClassifier().fit(X, y)
            QuantumInspiredDimensionalityReducer(3).fit(X)
            AmplitudeAmplificationSearch().search(lambda x: -x @ x, 2, max_iterations=2)
            after = np.random.get_state()
            assert_array_equal(state[1], after[1])
            self.assertEqual(state[2:], after[2:])
        finally:
            np.random.set_state(state)


class SearchTests(unittest.TestCase):
    def test_live_population_and_exact_cost(self):
        points = []
        def objective(x):
            points.append(tuple(x))
            return -np.dot(x, x)

        solver = AmplitudeAmplificationSearch(42)
        result = solver.search(objective, 2, population_size=20, max_iterations=6, tolerance=0)
        self.assertEqual(result["evaluations"], len(points))
        self.assertEqual(len(set(points)), 120)
        history = result["convergence_history"]
        self.assertTrue(np.all(np.diff(history) >= 0))
        self.assertGreater(history[-1], history[0])
        self.assertAlmostEqual(result["best_value"], max(-np.dot(x, x) for x in points))

    def test_per_dimension_bounds_reproducible_and_stop(self):
        def objective(x):
            self.assertTrue(5 <= x[0] <= 6 and -1 <= x[1] <= -0.99)
            return 1

        solver = AmplitudeAmplificationSearch()
        a = solver.search(objective, 2, [(5, 6), (-1, -0.99)], 10, 100)
        b = solver.search(objective, 2, [(5, 6), (-1, -0.99)], 10, 100)
        self.assertEqual(a["iterations"], 11)
        self.assertEqual(a["evaluations"], 110)
        assert_allclose(a["best_solution"], b["best_solution"])

    def test_invalid_search(self):
        for kwargs in ({"population_size": 1}, {"max_iterations": 0}, {"bounds": (0, 0)},
                       {"bounds": [(1, 2)]}, {"tolerance": -1}):
            with self.assertRaises(ValueError):
                AmplitudeAmplificationSearch().search(lambda x: 1, 2, **kwargs)
        with self.assertRaises(ValueError):
            AmplitudeAmplificationSearch().search(lambda x: np.nan, 1)
