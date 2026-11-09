from dataclasses import asdict, dataclass
from time import perf_counter

import numpy as np

from .line_search import strong_wolfe


@dataclass(frozen=True)
class Options:
    max_evaluations: int = 4000
    max_iterations: int = 4000
    gradient_tolerance: float = 1e-5
    c1: float = 1e-4
    c2: float = 0.9

    def __post_init__(self):
        if self.max_evaluations < 1 or self.max_iterations < 0:
            raise ValueError("Evaluation and iteration limits are invalid.")
        if self.gradient_tolerance <= 0 or not 0 < self.c1 < self.c2 < 1:
            raise ValueError("Tolerance or line search settings are invalid.")


class EvaluationLimit(Exception):
    pass


class Oracle:
    def __init__(self, function, limit):
        self.function = function
        self.limit = limit
        self.calls = 0

    def __call__(self, point):
        if self.calls >= self.limit:
            raise EvaluationLimit
        self.calls += 1
        return self.function(point)


@dataclass
class OptimizationResult:
    parameters: np.ndarray
    value: float
    gradient_norm: float
    iterations: int
    evaluations: int
    seconds: float
    status: str
    history: list
    curvature_skips: int
    direction_resets: int

    def summary(self):
        return {key: value for key, value in asdict(self).items() if key not in {"parameters", "history"}}


def inverse_bfgs_update(inverse, displacement, gradient_difference):
    curvature = float(displacement @ gradient_difference)
    threshold = 1e-12 * np.linalg.norm(displacement) * np.linalg.norm(gradient_difference)
    if not np.isfinite(curvature) or curvature <= max(threshold, np.finfo(float).tiny):
        return inverse, False
    product = inverse @ gradient_difference
    coefficient = (curvature + float(gradient_difference @ product)) / curvature ** 2
    updated = inverse + coefficient * np.outer(displacement, displacement)
    updated -= (np.outer(product, displacement) + np.outer(displacement, product)) / curvature
    updated = 0.5 * (updated + updated.T)
    if not np.all(np.isfinite(updated)):
        return inverse, False
    return updated, True


def minimize(function, initial, method, options=None):
    if method not in {"gd", "bfgs"}:
        raise ValueError("Method must be gd or bfgs.")
    settings = options or Options()
    oracle = Oracle(function, settings.max_evaluations)
    point = np.asarray(initial, dtype=float).copy()
    inverse = np.eye(len(point)) if method == "bfgs" else None
    curvature_skips = 0
    direction_resets = 0
    start = perf_counter()
    value, gradient = oracle(point)
    if not np.isfinite(value) or not np.all(np.isfinite(gradient)):
        raise ValueError("The initial objective and gradient must be finite.")
    history = [{"iteration": 0, "evaluations": 1, "objective": value,
                "gradient_norm": float(np.linalg.norm(gradient)), "seconds": perf_counter() - start, "step": 0.0}]
    status = "iteration_limit"
    for iteration in range(1, settings.max_iterations + 1):
        if np.linalg.norm(gradient) <= settings.gradient_tolerance:
            status = "gradient_tolerance"
            break
        direction = -gradient if method == "gd" else -(inverse @ gradient)
        if not np.all(np.isfinite(direction)) or float(direction @ gradient) >= 0:
            direction = -gradient
            if method == "bfgs":
                inverse = np.eye(len(point))
                direction_resets += 1
        try:
            accepted = strong_wolfe(oracle, point, value, gradient, direction, settings.c1, settings.c2)
            if accepted is None and method == "bfgs":
                inverse = np.eye(len(point))
                direction = -gradient
                direction_resets += 1
                accepted = strong_wolfe(oracle, point, value, gradient, direction, settings.c1, settings.c2)
        except EvaluationLimit:
            status = "evaluation_limit"
            break
        if accepted is None:
            status = "line_search_failed"
            break
        displacement = accepted.step * direction
        if method == "bfgs":
            difference = accepted.gradient - gradient
            inverse, updated = inverse_bfgs_update(inverse, displacement, difference)
            curvature_skips += int(not updated)
        point = point + displacement
        value, gradient = accepted.value, accepted.gradient
        history.append({"iteration": iteration, "evaluations": oracle.calls, "objective": value,
                        "gradient_norm": float(np.linalg.norm(gradient)), "seconds": perf_counter() - start,
                        "step": accepted.step})
    gradient_norm = float(np.linalg.norm(gradient))
    if gradient_norm <= settings.gradient_tolerance:
        status = "gradient_tolerance"
    elif oracle.calls == settings.max_evaluations and status == "iteration_limit":
        status = "evaluation_limit"
    return OptimizationResult(point, float(value), gradient_norm, len(history) - 1, oracle.calls,
                              perf_counter() - start, status, history, curvature_skips, direction_resets)
