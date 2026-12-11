import os

# Request a single thread before NumPy loads so timing comparisons use the same policy.
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import argparse
from pathlib import Path

from annopt.datasets import DATASETS
from annopt.experiment import run_suite
from annopt.optimizers import Options


def main():
    parser = argparse.ArgumentParser(description="Compare numerical methods for neural network weight optimization.")
    # The defaults reproduce the three tasks and ten paired runs per task.
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 17, 27, 37, 47, 57, 67, 77, 87, 97])
    parser.add_argument("--max-evaluations", type=int, default=4000)
    parser.add_argument("--max-iterations", type=int, default=4000)
    parser.add_argument("--gradient-tolerance", type=float, default=1e-5)
    parser.add_argument("--output", type=Path, default=Path("results/reproduced"))
    parser.add_argument("--no-plots", action="store_true")
    arguments = parser.parse_args()
    # Pass one set of limits and tolerances to both optimizers for every pair.
    options = Options(arguments.max_evaluations, arguments.max_iterations, arguments.gradient_tolerance)
    run_suite(arguments.datasets, arguments.seeds, options, arguments.output, not arguments.no_plots)


if __name__ == "__main__":
    main()
