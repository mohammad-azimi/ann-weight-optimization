import os

# Match the experiment's single-thread setting before importing NumPy.
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import argparse
import json
import unittest
from pathlib import Path

import numpy as np

from annopt.network import MLP
from tests.test_numerics import finite_difference_error


def main():
    parser = argparse.ArgumentParser(description="Verify backpropagation, optimizers, data partitions and saved models.")
    parser.add_argument("--output", type=Path, default=Path("results/verification.json"))
    arguments = parser.parse_args()
    # Use reproducible inputs to check backpropagation for each output type.
    generator = np.random.default_rng(42)
    checks = []
    for task, layers in (("binary", (2, 4, 1)), ("multiclass", (3, 4, 3)), ("regression", (2, 4, 3, 1))):
        model = MLP(layers, task, 0.01)
        features = generator.normal(size=(9, layers[0]))
        if task == "regression":
            targets = generator.normal(size=9)
        else:
            targets = generator.integers(0, layers[-1] if task == "multiclass" else 2, 9)
        # Record both the relative error and the largest error in any component.
        relative, absolute = finite_difference_error(model, features, targets)
        checks.append({"task": task, "architecture": list(layers), "parameters": model.parameter_count,
                       "relative_gradient_error": relative, "maximum_absolute_gradient_error": absolute,
                       "passed": relative < 1e-7 and absolute < 1e-7})
    suite = unittest.defaultTestLoader.discover(str(Path(__file__).parent / "tests"))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    # Save the numerical errors alongside the test counts for the report.
    payload = {"tests_run": result.testsRun, "failures": len(result.failures), "errors": len(result.errors),
               "all_passed": result.wasSuccessful() and all(check["passed"] for check in checks),
               "finite_difference_step": "1e-6 times max(1, abs(parameter))", "gradient_checks": checks}
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    # A nonzero exit code lets the setup script detect a failed verification.
    raise SystemExit(0 if payload["all_passed"] else 1)


if __name__ == "__main__":
    main()
