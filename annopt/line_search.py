from dataclasses import dataclass

import numpy as np


@dataclass
class SearchResult:
    step: float
    value: float
    gradient: np.ndarray


def strong_wolfe(oracle, point, value, gradient, direction, c1=1e-4, c2=0.9, max_steps=40):
    derivative_zero = float(gradient @ direction)
    if derivative_zero >= 0 or not np.isfinite(derivative_zero):
        return None
    cache = {0.0: (value, gradient, derivative_zero)}

    def evaluate(step):
        if step not in cache:
            trial_value, trial_gradient = oracle(point + step * direction)
            cache[step] = trial_value, trial_gradient, float(trial_gradient @ direction)
        return cache[step]

    def zoom(low, high):
        for _ in range(max_steps):
            step = 0.5 * (low + high)
            trial_value, trial_gradient, derivative = evaluate(step)
            low_value = evaluate(low)[0]
            if not np.isfinite(trial_value) or trial_value > value + c1 * step * derivative_zero or trial_value >= low_value:
                high = step
            else:
                if np.isfinite(derivative) and abs(derivative) <= -c2 * derivative_zero:
                    return SearchResult(step, trial_value, trial_gradient)
                if not np.isfinite(derivative):
                    high = step
                    continue
                if derivative * (high - low) >= 0:
                    high = low
                low = step
            if abs(high - low) <= 1e-14 * max(1.0, abs(low), abs(high)):
                break
        return None

    previous_step = 0.0
    previous_value = value
    step = 1.0
    for index in range(max_steps):
        trial_value, trial_gradient, derivative = evaluate(step)
        if not np.isfinite(trial_value) or trial_value > value + c1 * step * derivative_zero or (index > 0 and trial_value >= previous_value):
            return zoom(previous_step, step)
        if np.isfinite(derivative) and abs(derivative) <= -c2 * derivative_zero:
            return SearchResult(step, trial_value, trial_gradient)
        if not np.isfinite(derivative) or derivative >= 0:
            return zoom(step, previous_step)
        previous_step, previous_value = step, trial_value
        step = min(2.0 * step, 1e6)
        if step == previous_step:
            break
    return None
