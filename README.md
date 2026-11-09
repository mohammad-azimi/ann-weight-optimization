# Numerical Methods for Neural Network Weight Optimization

A Python project for Methods of Optimization and Decision Making. It compares full batch gradient descent and BFGS for finding neural network weights and biases. Both methods use a shared backpropagation subroutine and strong Wolfe line search, implemented directly with NumPy.

## Windows setup

Extract the entire archive, open the `ann-weight-optimization` folder in VS Code, and open a CMD terminal in that folder. Python 3.10 or later is required. Python 3.12 is recommended.

```cmd
py -3 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
python verify.py
python demo.py
```

Alternatively, double click `SETUP.cmd` once and then `RUN_DEMO.cmd`. The first setup requires an internet connection for installing NumPy and Matplotlib. All datasets and reference results are included, so the project works offline after setup. A CPU is sufficient.

The graphical explorer lets you change the dataset and seed. It shows convergence, the final training objective, joint evaluation counts, measured time and test predictions. It reads saved results; it does not train networks when a control changes. Use `run_experiments.py` for a fresh experiment.

## Reproduce the complete experiment

```cmd
python run_experiments.py --output results\my_run
```

The default experiment trains 60 networks: three tasks, ten seeds and two methods. The supplied results are in `results/reference`. Select an unused output folder for each new run. Existing experiments are protected from accidental overwrite.

```cmd
python run_experiments.py --seeds 7 --output results\single_seed
python demo.py --results results\my_run
python plot_results.py --results results\my_run
```

All settings can be inspected with `python run_experiments.py --help`. `--max-evaluations` controls the joint loss and gradient allowance for each training run, including rejected line search trials and the initial evaluation. Data preparation and held out prediction scoring do not consume this allowance.

## Numerical verification

```cmd
python verify.py
```

There are 20 tests covering backpropagation against central finite differences, stable losses, known quadratic solutions, the Rosenbrock minimum, strong Wolfe conditions, BFGS secant and curvature properties, the evaluation allowance, disjoint partitions, scaling and saved model predictions. The JSON evidence is written to `results/verification.json`.

## Supplied results

| Task | GD test score | BFGS test score | Score |
| --- | ---: | ---: | --- |
| Continuous XOR | 0.9738 | 0.9738 | Mean accuracy |
| Iris | 0.9500 | 0.9533 | Mean accuracy |
| Nonlinear regression | 0.2107 | 0.0540 | Mean RMSE |

BFGS reaches the gradient tolerance in all 30 runs. Gradient descent reaches its evaluation limit in all 30. Classification scores are similar, and gradient descent achieves a lower mean final training objective on XOR. These results support task specific conclusions rather than a universal optimizer ranking. Standard deviations, costs, target results and limitations are in the report and `results/reference/SUMMARY.md`.

## Saved model prediction

```cmd
python predict.py --model results\reference\runs\iris\seed_7\bfgs\model.npz --values 5.1 3.5 1.4 0.2
python predict.py --model results\reference\runs\regression\seed_7\bfgs\model.npz --values 1.2
```

For batch prediction, use `--input features.csv` with numeric feature columns only. Add `--skip-header` if the file has a header and `--output predictions.csv` to save results. Iris input order is sepal length, sepal width, petal length, petal width. Classes 0, 1 and 2 mean setosa, versicolor and virginica. A model includes its training scaler; supply original feature values.

## Files

| Path | Purpose |
| --- | --- |
| `reports/Neural_Network_Optimization_Report.docx` | Complete English report with equations, algorithms, results and figures |
| `TASK.md` | Working task formulation and the selected scope |
| `annopt/network.py` | Forward propagation, objective and backpropagation |
| `annopt/line_search.py` | Strong Wolfe line search |
| `annopt/optimizers.py` | Gradient descent and dense BFGS |
| `annopt/datasets.py` | Dataset loading, partitions and training scaler |
| `annopt/experiment.py` | Paired runs, output files and aggregation |
| `annopt/metrics.py` | Accuracy, macro F1, RMSE, MAE and R squared |
| `annopt/plots.py` | Exported convergence and prediction figures |
| `run_experiments.py` | Experiment command line entry point |
| `demo.py` | Graphical explorer for saved results |
| `plot_results.py` | Recreate figures from an experiment |
| `predict.py` | Prediction with a saved model |
| `audit_results.py` | Recompute saved losses, scores, partitions and initialization fingerprints |
| `verify.py` and `tests/` | Numerical verification |
| `data/iris.csv` | Included corrected Iris data |
| `results/reference/raw_results.csv` | Every final run, including held out scores and stopping status |
| `results/reference/summary.csv` | Mean, standard deviation and median results |
| `results/reference/paired_comparisons.csv` | Seed matched differences and cost ratios |
| `results/reference/budget_comparison.csv` | Accepted objective at common evaluation allowances |
| `results/reference/runs/` | Histories, metrics, weights and test predictions for every run |
| `results/reference/splits/` | Train, validation and test indices with scaler values |
| `results/reference/config.json` | Settings, versions and dataset fingerprints |
| `results/reference/figures/` | Figures in PNG and SVG formats |

The experiments use fixed architectures and regularization. Validation and test observations never select a model or influence gradient updates. The final accepted iterate is evaluated. Classification splits are stratified and approximately 60/20/20; integer rounding yields 359/119/122 observations on XOR. The Iris and regression counts are exactly 90/30/30 and 240/80/80.

Dense BFGS is intended for small networks because it stores a P by P matrix. This project does not require a GPU, TensorFlow, PyTorch or SciPy. Training does not call library optimization routines or automatic differentiation.

On Linux or macOS, create an environment with `python3 -m venv .venv`, activate it with `source .venv/bin/activate`, then use the same Python commands with forward slashes in paths. The graphical explorer needs a desktop display; the experiment and prediction commands do not.

## References

1. Rumelhart, Hinton and Williams. Learning representations by back-propagating errors. Nature, 1986. https://doi.org/10.1038/323533a0
2. Nocedal and Wright. Numerical Optimization, second edition, 2006. https://users.iems.northwestern.edu/~nocedal/book/toc.html
3. UCI Iris dataset. https://archive.ics.uci.edu/dataset/53/iris
4. Corrected Iris distribution. https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_iris.html
