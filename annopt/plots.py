import csv
import json
from pathlib import Path

import matplotlib

# Batch plots should render on machines without a desktop display.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from .datasets import load_dataset
from .experiment import load_model


COLORS = {"gd": "#2767a0", "bfgs": "#c4671d"}
LABELS = {"gd": "Gradient descent", "bfgs": "BFGS"}


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def save_figure(figure, folder, name):
    # Keep a raster copy for quick viewing and a vector copy for the report.
    figure.savefig(folder / (name + ".png"), dpi=180, bbox_inches="tight", facecolor="white")
    figure.savefig(folder / (name + ".svg"), bbox_inches="tight", facecolor="white")
    plt.close(figure)


def generate_plots(directory):
    directory = Path(directory)
    figures = directory / "figures"
    figures.mkdir(exist_ok=True)
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    rows = read_csv(directory / "raw_results.csv")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.18, "figure.dpi": 120})
    maximum = config["options"]["max_evaluations"]
    # A shared logarithmic grid lets us compare methods at the same evaluation counts.
    grid = np.unique(np.geomspace(1, maximum, 200).astype(int))
    for name in config["datasets"]:
        figure, axes = plt.subplots(1, 2, figsize=(10.2, 3.6), constrained_layout=True)
        for method in ("gd", "bfgs"):
            curves = []
            for seed in config["seeds"]:
                history = read_csv(directory / "runs" / name / ("seed_" + str(seed)) / method / "history.csv")
                calls = np.array([int(item["evaluations"]) for item in history])
                values = np.array([float(item["objective"]) for item in history])
                # Carry forward the most recent accepted value between recorded points.
                indices = np.maximum(np.searchsorted(calls, grid, side="right") - 1, 0)
                curves.append(values[indices])
                axes[1].plot(calls, values, color=COLORS[method], alpha=0.23, linewidth=0.8)
            curves = np.array(curves)
            # Use the interquartile range to show variation across seeds.
            low, median, high = np.percentile(curves, [25, 50, 75], axis=0)
            axes[0].plot(grid, median, color=COLORS[method], label=LABELS[method], linewidth=2)
            axes[0].fill_between(grid, low, high, color=COLORS[method], alpha=0.16)
        for axis in axes:
            axis.set_xscale("log")
            axis.set_yscale("log")
            axis.set_xlabel("Joint objective and gradient evaluations")
            axis.set_ylabel("Regularized training objective")
            axis.axhline(config["target_objectives"][name], color="#555555", linestyle=":", linewidth=1)
        axes[0].set_title("Median and interquartile range")
        axes[1].set_title("All individual runs")
        axes[0].legend(frameon=False)
        figure.suptitle(name.capitalize() + " convergence")
        save_figure(figure, figures, name + "_convergence")
    # Connect timings from the same seed to show the paired comparison.
    figure, axes = plt.subplots(1, len(config["datasets"]), figsize=(10.2, 3.5), squeeze=False, constrained_layout=True)
    for axis, name in zip(axes[0], config["datasets"]):
        for seed in config["seeds"]:
            pair = {row["method"]: row for row in rows if row["dataset"] == name and int(row["seed"]) == seed}
            axis.plot([0, 1], [float(pair[method]["seconds"]) for method in ("gd", "bfgs")], color="#b0b0b0", linewidth=0.8)
        for index, method in enumerate(("gd", "bfgs")):
            values = [float(row["seconds"]) for row in rows if row["dataset"] == name and row["method"] == method]
            axis.scatter(np.full(len(values), index), values, c=COLORS[method], s=22, zorder=3)
            axis.scatter(index, np.median(values), c="black", marker="_", s=160, zorder=4)
        axis.set_xticks([0, 1], ["GD", "BFGS"])
        axis.set_yscale("log")
        axis.set_ylabel("Optimization time in seconds")
        axis.set_title(name.capitalize())
        axis.set_xlim(-0.35, 1.35)
    save_figure(figure, figures, "paired_runtime")
    # Use the first configured seed as a fixed example for all prediction plots.
    seed = config["seeds"][0]
    for name in config["datasets"]:
        dataset = load_dataset(name, seed)
        figure, axes = plt.subplots(1, 2, figsize=(9.8, 3.6), constrained_layout=True)
        for axis, method in zip(axes, ("gd", "bfgs")):
            model, parameters, mean, scale = load_model(directory / "runs" / name / ("seed_" + str(seed)) / method / "model.npz")
            features, targets = dataset.split("test")
            if name == "xor":
                # Plot in original input coordinates and scale the grid before inference.
                coordinate = np.linspace(-1, 1, 220)
                left, right = np.meshgrid(coordinate, coordinate)
                mesh = np.column_stack([left.ravel(), right.ravel()])
                probability = model.predict_proba(parameters, (mesh - mean) / scale)[:, 1].reshape(left.shape)
                axis.contourf(left, right, probability, levels=np.linspace(0, 1, 15), cmap="RdBu", alpha=0.8)
                # Equal class probabilities define the binary decision boundary.
                axis.contour(left, right, probability, levels=[0.5], colors="black", linewidths=1)
                raw = dataset.features[dataset.test_indices]
                axis.scatter(raw[:, 0], raw[:, 1], c=targets, cmap="RdBu", edgecolors="black", linewidths=0.3, s=18)
                axis.set_xlabel("Input x1")
                axis.set_ylabel("Input x2")
            elif name == "regression":
                # Compare the fitted curve with the noiseless signal and test observations.
                coordinate = np.linspace(-3, 3, 350).reshape(-1, 1)
                prediction = model.predict(parameters, (coordinate - mean) / scale)
                axis.scatter(dataset.features[dataset.test_indices, 0], targets, s=13, color="#777777", alpha=0.65, label="Test observations")
                axis.plot(coordinate[:, 0], np.sin(2 * coordinate[:, 0]) + 0.3 * coordinate[:, 0], color="black", linestyle="--", linewidth=1, label="True signal")
                axis.plot(coordinate[:, 0], prediction, color=COLORS[method], linewidth=2, label="Prediction")
                axis.set_xlabel("Input x")
                axis.set_ylabel("Output y")
                axis.legend(frameon=False, fontsize=8)
            else:
                prediction = model.predict(parameters, features)
                # The diagonal counts correct predictions for each Iris class.
                confusion = np.zeros((3, 3), dtype=int)
                np.add.at(confusion, (targets.astype(int), prediction), 1)
                axis.imshow(confusion, cmap="Blues", vmin=0, vmax=max(confusion.max(), 1))
                for row_index in range(3):
                    for column_index in range(3):
                        axis.text(column_index, row_index, confusion[row_index, column_index], ha="center", va="center",
                                  color="white" if confusion[row_index, column_index] > confusion.max() / 2 else "black")
                axis.set_xticks(range(3), dataset.class_names, rotation=20)
                axis.set_yticks(range(3), dataset.class_names)
                axis.set_xlabel("Predicted class")
                axis.set_ylabel("True class")
                axis.grid(False)
            axis.set_title(LABELS[method])
        figure.suptitle(name.capitalize() + " predictions for seed " + str(seed))
        save_figure(figure, figures, name + "_predictions")
