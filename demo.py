import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Explore trained networks and numerical convergence.")
    parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parent / "results" / "reference")
    parser.add_argument("--save", type=Path)
    parser.add_argument("--dataset", choices=("xor", "iris", "regression"))
    parser.add_argument("--seed", type=int)
    arguments = parser.parse_args()
    # Select a headless backend for image export before pyplot loads a backend.
    if arguments.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.widgets import RadioButtons, Slider
    from annopt.datasets import load_dataset
    from annopt.experiment import load_model

    # Read the available datasets and seeds from the saved experiment.
    config_path = arguments.results / "config.json"
    if not config_path.exists():
        parser.error("Results are missing. Run run_experiments.py first or select --results.")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    names, seeds = config["datasets"], config["seeds"]
    initial_name = arguments.dataset or names[0]
    initial_seed = arguments.seed if arguments.seed is not None else seeds[0]
    if initial_name not in names or initial_seed not in seeds:
        parser.error("The selected dataset or seed is not available in this experiment.")
    colors = {"gd": "#2767a0", "bfgs": "#c4671d"}
    labels = {"gd": "Gradient descent", "bfgs": "BFGS"}
    figure = plt.figure(figsize=(12.5, 8.0), facecolor="white")
    figure.canvas.manager.set_window_title("Neural Network Weight Optimization")
    figure.suptitle("Neural Network Weight Optimization", fontsize=19, x=0.56, y=0.975)
    convergence = figure.add_axes([0.27, 0.54, 0.69, 0.34])
    predictions = [figure.add_axes([0.27, 0.12, 0.31, 0.29]), figure.add_axes([0.65, 0.12, 0.31, 0.29])]
    # Keep the selection controls separate from the shared curve and prediction panels.
    controls = figure.add_axes([0.025, 0.69, 0.18, 0.15], facecolor="#f5f6f7")
    radio = RadioButtons(controls, names, active=names.index(initial_name))
    figure.text(0.025, 0.88, "Dataset", fontsize=12, weight="bold")
    slider_axis = figure.add_axes([0.08, 0.575, 0.115, 0.027])
    # The slider indexes the seed list and needs a nonempty range for a single-seed run.
    slider = Slider(slider_axis, "Run", 0, max(len(seeds) - 1, 1), valinit=seeds.index(initial_seed), valstep=1)
    details = figure.text(0.025, 0.51, "", fontsize=10, va="top", linespacing=1.65, family="DejaVu Sans")
    figure.text(0.025, 0.08, "Saved results\nFinal accepted iterates\nSame initial weights", fontsize=9, color="#555555", linespacing=1.6)
    state = {"dataset": initial_name, "seed": initial_seed}

    def redraw():
        # Reconstruct the selected split and load both trained models for that seed.
        name, seed = state["dataset"], state["seed"]
        dataset = load_dataset(name, seed)
        convergence.clear()
        metrics = {}
        for axis, method in zip(predictions, ("gd", "bfgs")):
            axis.clear()
            folder = arguments.results / "runs" / name / ("seed_" + str(seed)) / method
            metrics[method] = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
            with (folder / "history.csv").open(newline="", encoding="utf-8") as stream:
                history = list(csv.DictReader(stream))
            # Evaluations include line search trials, which lets both curves share a cost axis.
            convergence.plot([int(row["evaluations"]) for row in history],
                             [float(row["objective"]) for row in history], label=labels[method], color=colors[method], linewidth=2)
            model, parameters, mean, scale = load_model(folder / "model.npz")
            features, targets = dataset.split("test")
            if name == "xor":
                # Draw the positive-class probability and its 0.5 decision boundary.
                coordinate = np.linspace(-1, 1, 150)
                left, right = np.meshgrid(coordinate, coordinate)
                raw_mesh = np.column_stack([left.ravel(), right.ravel()])
                probabilities = model.predict_proba(parameters, (raw_mesh - mean) / scale)[:, 1].reshape(left.shape)
                axis.contourf(left, right, probabilities, levels=np.linspace(0, 1, 15), cmap="RdBu", alpha=0.8)
                axis.contour(left, right, probabilities, levels=[0.5], colors="black", linewidths=0.8)
                raw = dataset.features[dataset.test_indices]
                axis.scatter(raw[:, 0], raw[:, 1], c=targets, cmap="RdBu", s=14, edgecolor="black", linewidth=0.3)
                axis.set_xlabel("x1")
                axis.set_ylabel("x2")
            elif name == "regression":
                # Display the noisy test points, generating function and learned curve.
                coordinate = np.linspace(-3, 3, 250).reshape(-1, 1)
                axis.scatter(dataset.features[dataset.test_indices, 0], targets, color="#777777", s=12, alpha=0.6)
                axis.plot(coordinate[:, 0], np.sin(2 * coordinate[:, 0]) + 0.3 * coordinate[:, 0], "k--", linewidth=1)
                axis.plot(coordinate[:, 0], model.predict(parameters, (coordinate - mean) / scale), color=colors[method], linewidth=2)
                axis.set_xlabel("x")
                axis.set_ylabel("y")
            else:
                # Rows represent true species and columns represent predicted species.
                prediction = model.predict(parameters, features)
                confusion = np.zeros((3, 3), dtype=int)
                np.add.at(confusion, (targets.astype(int), prediction), 1)
                axis.imshow(confusion, cmap="Blues", vmin=0, vmax=10)
                for row_index in range(3):
                    for column_index in range(3):
                        axis.text(column_index, row_index, confusion[row_index, column_index], ha="center", va="center",
                                  color="white" if confusion[row_index, column_index] > 5 else "black")
                axis.set_xticks(range(3), ["Set", "Ver", "Vir"])
                axis.set_yticks(range(3), ["Set", "Ver", "Vir"])
                axis.set_xlabel("Predicted class")
                axis.set_ylabel("True class")
            metric = "test_rmse" if name == "regression" else "test_accuracy"
            metric_label = "RMSE" if name == "regression" else "Accuracy"
            axis.set_title(f"{labels[method]}   {metric_label} {metrics[method][metric]:.4f}", fontsize=10)
            axis.spines[["top", "right"]].set_visible(False)
        convergence.set_xscale("log")
        convergence.set_yscale("log")
        convergence.set_xlabel("Joint objective and gradient evaluations")
        convergence.set_ylabel("Training objective")
        convergence.set_title(("XOR" if name == "xor" else name.capitalize()) + "   seed " + str(seed), fontsize=12)
        convergence.grid(alpha=0.2)
        convergence.spines[["top", "right"]].set_visible(False)
        convergence.legend(frameon=False)
        # Show comparable run statistics next to the plots in the presentation.
        text = ["Seed " + str(seed), "Network " + " / ".join(map(str, dataset.layers)), ""]
        for method in ("gd", "bfgs"):
            item = metrics[method]
            text.extend([labels[method], f"Objective  {item['value']:.5f}", f"Calls  {item['evaluations']}",
                         f"Time  {item['seconds']:.3f} s", item["status"].replace("_", " ").capitalize(), ""])
        details.set_text("\n".join(text))
        figure.canvas.draw_idle()

    # Both widgets update the same selection and redraw the paired results.
    def select_dataset(label):
        state["dataset"] = label
        redraw()

    def select_seed(value):
        state["seed"] = seeds[min(int(value), len(seeds) - 1)]
        redraw()

    radio.on_clicked(select_dataset)
    slider.on_changed(select_seed)
    redraw()
    if arguments.save:
        arguments.save.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(arguments.save, dpi=160, facecolor="white")
        print("Demo image saved to " + str(arguments.save.resolve()))
    else:
        plt.show()


if __name__ == "__main__":
    main()
