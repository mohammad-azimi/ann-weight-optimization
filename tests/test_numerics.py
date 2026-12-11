import tempfile
import unittest
from pathlib import Path

import numpy as np

from annopt.datasets import load_dataset, load_raw
from annopt.experiment import load_model, save_model
from annopt.line_search import strong_wolfe
from annopt.metrics import evaluate
from annopt.network import MLP
from annopt.optimizers import Options, Oracle, inverse_bfgs_update, minimize


def finite_difference_error(model, features, targets, seed=8):
    parameters = model.initialize(seed)
    _, analytical = model.loss_and_gradient(parameters, features, targets)
    numerical = np.zeros_like(parameters)
    # Approximate each derivative using symmetric perturbations of one parameter.
    for index in range(len(parameters)):
        # Scale the step with parameter size and keep a minimum step near zero.
        step = 1e-6 * max(1.0, abs(parameters[index]))
        positive, negative = parameters.copy(), parameters.copy()
        positive[index] += step
        negative[index] -= step
        numerical[index] = (model.loss_and_gradient(positive, features, targets)[0] -
                            model.loss_and_gradient(negative, features, targets)[0]) / (2.0 * step)
    # Bound the denominator below by one to avoid amplifying errors near zero.
    relative = np.linalg.norm(analytical - numerical) / max(1.0, np.linalg.norm(analytical), np.linalg.norm(numerical))
    return float(relative), float(np.max(np.abs(analytical - numerical)))


class BackpropagationTests(unittest.TestCase):
    def check_task(self, task, layers, regularization):
        # Generate the same features on every run and choose targets for this task.
        generator = np.random.default_rng(42)
        features = generator.normal(size=(9, layers[0]))
        if task == "regression":
            targets = generator.normal(size=9)
        else:
            targets = generator.integers(0, layers[-1] if task == "multiclass" else 2, size=9)
        relative, absolute = finite_difference_error(MLP(layers, task, regularization), features, targets)
        self.assertLess(relative, 1e-7)
        self.assertLess(absolute, 1e-7)

    def test_binary_gradient(self):
        self.check_task("binary", (2, 4, 1), 0.01)

    def test_multiclass_gradient(self):
        self.check_task("multiclass", (3, 4, 3), 0.01)

    def test_deep_regression_gradient(self):
        # Two hidden layers exercise repeated applications of the chain rule.
        self.check_task("regression", (2, 4, 3, 1), 0.01)

    def test_unregularized_gradient(self):
        # Verify the data-loss gradient when the weight penalty is disabled.
        self.check_task("binary", (2, 4, 1), 0.0)

    def test_stable_large_binary_logits(self):
        # Extreme, incorrect logits should produce finite loss and derivatives.
        model = MLP((1, 1), "binary", 0.0)
        value, gradient = model.loss_and_gradient(np.array([1000.0, 0.0]), np.array([[1.0], [-1.0]]), np.array([0, 1]))
        self.assertAlmostEqual(value, 1000.0)
        self.assertTrue(np.all(np.isfinite(gradient)))

    def test_stable_large_multiclass_logits(self):
        # Stress the softmax with widely separated logits and a low-probability target.
        model = MLP((1, 3), "multiclass", 0.0)
        parameters = np.array([1000.0, 0.0, -1000.0, 0.0, 0.0, 0.0])
        value, gradient = model.loss_and_gradient(parameters, np.array([[1.0]]), np.array([2]))
        self.assertAlmostEqual(value, 2000.0)
        self.assertTrue(np.all(np.isfinite(gradient)))
        self.assertAlmostEqual(model.predict_proba(parameters, np.array([[1.0]])).sum(), 1.0)


class OptimizationTests(unittest.TestCase):
    def setUp(self):
        # The positive-definite quadratic gives both methods a known minimizer.
        self.matrix = np.array([[4.0, 1.0], [1.0, 3.0]])
        self.linear = np.array([-1.0, 2.0])
        self.optimum = -np.linalg.solve(self.matrix, self.linear)

    def quadratic(self, point):
        return float(0.5 * point @ self.matrix @ point + self.linear @ point), self.matrix @ point + self.linear

    def test_gradient_descent_known_quadratic(self):
        result = minimize(self.quadratic, np.array([3.0, -2.0]), "gd", Options(500, 500, 1e-8))
        np.testing.assert_allclose(result.parameters, self.optimum, atol=1e-7)
        self.assertEqual(result.status, "gradient_tolerance")

    def test_bfgs_known_quadratic(self):
        result = minimize(self.quadratic, np.array([3.0, -2.0]), "bfgs", Options(500, 500, 1e-8))
        np.testing.assert_allclose(result.parameters, self.optimum, atol=1e-7)
        self.assertEqual(result.status, "gradient_tolerance")

    def test_bfgs_rosenbrock(self):
        # The curved Rosenbrock valley tests BFGS on a nonquadratic objective.
        def rosenbrock(point):
            left, right = point
            value = 100.0 * (right - left ** 2) ** 2 + (1.0 - left) ** 2
            gradient = np.array([-400.0 * left * (right - left ** 2) + 2.0 * (left - 1.0), 200.0 * (right - left ** 2)])
            return float(value), gradient
        result = minimize(rosenbrock, np.array([-1.2, 1.0]), "bfgs", Options(1500, 1000, 1e-7))
        np.testing.assert_allclose(result.parameters, [1.0, 1.0], atol=1e-6)
        self.assertLess(result.value, 1e-12)

    def test_wolfe_conditions(self):
        point = np.array([3.0, -2.0])
        value, gradient = self.quadratic(point)
        direction = -gradient
        accepted = strong_wolfe(Oracle(self.quadratic, 100), point, value, gradient, direction)
        self.assertIsNotNone(accepted)
        # Verify sufficient decrease and the directional derivative bound directly.
        self.assertLessEqual(accepted.value, value + 1e-4 * accepted.step * (gradient @ direction))
        self.assertLessEqual(abs(accepted.gradient @ direction), 0.9 * abs(gradient @ direction))

    def test_bfgs_secant_and_positive_definiteness(self):
        displacement = np.array([0.5, -0.3])
        difference = self.matrix @ displacement
        inverse, updated = inverse_bfgs_update(np.eye(2), displacement, difference)
        self.assertTrue(updated)
        # The new inverse should satisfy H @ y = s and remain positive definite.
        np.testing.assert_allclose(inverse @ difference, displacement, atol=1e-12)
        self.assertGreater(np.linalg.eigvalsh(inverse).min(), 0)

    def test_bad_curvature_is_rejected(self):
        # Negative curvature must leave the previous inverse estimate intact.
        inverse, updated = inverse_bfgs_update(np.eye(2), np.ones(2), -np.ones(2))
        self.assertFalse(updated)
        np.testing.assert_array_equal(inverse, np.eye(2))

    def test_budget_is_strict_and_result_is_consistent(self):
        # With a tiny budget, the objective must still match the returned parameters.
        for method in ("gd", "bfgs"):
            result = minimize(self.quadratic, np.array([3.0, -2.0]), method, Options(2, 100))
            self.assertEqual(result.evaluations, 2)
            self.assertEqual(result.status, "evaluation_limit")
            self.assertAlmostEqual(result.value, self.quadratic(result.parameters)[0])

    def test_monotonic_accepted_objectives(self):
        # Sufficient decrease should make the accepted objective history nonincreasing.
        for method in ("gd", "bfgs"):
            result = minimize(self.quadratic, np.array([3.0, -2.0]), method)
            self.assertTrue(np.all(np.diff([row["objective"] for row in result.history]) <= 1e-12))


class DataAndPersistenceTests(unittest.TestCase):
    def test_xor_labels_match_exclusive_or(self):
        features, targets, *_ = load_raw("xor")
        expected = np.not_equal(features[:, 0] > 0, features[:, 1] > 0).astype(int)
        np.testing.assert_array_equal(targets, expected)

    def test_disjoint_complete_partitions(self):
        # Each sample should occur once across the three partitions.
        for name in ("xor", "iris", "regression"):
            dataset = load_dataset(name, 7)
            indices = np.concatenate([dataset.train_indices, dataset.validation_indices, dataset.test_indices])
            np.testing.assert_array_equal(np.sort(indices), np.arange(len(dataset.targets)))

    def test_scaler_uses_only_training_data(self):
        # Check that the scaler uses training statistics and centers the training rows.
        dataset = load_dataset("iris", 7)
        np.testing.assert_allclose(dataset.mean, dataset.features[dataset.train_indices].mean(axis=0))
        np.testing.assert_allclose(dataset.split("train")[0].mean(axis=0), np.zeros(4), atol=1e-12)

    def test_deterministic_split_and_initialization(self):
        # A repeated seed reproduces the inputs for a fair comparison.
        first, second = load_dataset("xor", 7), load_dataset("xor", 7)
        np.testing.assert_array_equal(first.train_indices, second.train_indices)
        model = MLP(first.layers, first.task)
        initial = model.initialize(10007)
        np.testing.assert_array_equal(initial, model.initialize(10007))
        features, targets = first.split("train")
        function = lambda parameters: model.loss_and_gradient(parameters, features, targets)
        result = minimize(function, initial, "gd", Options(10, 10))
        # The optimizer must leave the caller's starting vector reusable.
        np.testing.assert_array_equal(initial, model.initialize(10007))
        self.assertFalse(np.array_equal(initial, result.parameters))

    def test_model_round_trip_preserves_predictions(self):
        dataset = load_dataset("iris", 7)
        model = MLP(dataset.layers, dataset.task)
        parameters = model.initialize(10007)
        # Check that the saved weights and input statistics reproduce the predictions.
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "model.npz"
            save_model(path, model, parameters, parameters, dataset)
            restored, weights, mean, scale = load_model(path)
            features = dataset.features[dataset.test_indices]
            np.testing.assert_allclose(model.predict_proba(parameters, dataset.transform(features)),
                                       restored.predict_proba(weights, (features - mean) / scale), atol=0, rtol=0)

    def test_metrics_match_known_binary_case(self):
        # A hand-picked model classifies both examples correctly.
        model = MLP((1, 1), "binary", 0.0)
        metrics = evaluate(model, np.array([1.0, 0.0]), np.array([[-1.0], [1.0]]), np.array([0, 1]))
        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertEqual(metrics["macro_f1"], 1.0)


if __name__ == "__main__":
    unittest.main()
