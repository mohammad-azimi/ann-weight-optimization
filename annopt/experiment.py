import csv
import hashlib
import json
import platform
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .datasets import load_dataset, load_raw
from .metrics import evaluate
from .network import MLP
from .optimizers import Options, minimize


# Compare effort at fixed objective targets and objective values at fixed budgets.
TARGETS = {"xor": 0.10, "iris": 0.10, "regression": 0.01}
BUDGETS = (100, 250, 500, 1000, 2000, 4000)


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    # Combine metric columns from all tasks in first-seen order.
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def save_model(path, model, parameters, initial, dataset):
    # Save the scaler for inference and the initial parameters for pairing checks.
    np.savez_compressed(path, parameters=parameters, initial_parameters=initial,
                        layers=np.array(model.layers), task=np.array(model.task),
                        regularization=np.array(model.regularization), mean=dataset.mean, scale=dataset.scale,
                        class_names=np.array(dataset.class_names, dtype=str), dataset=np.array(dataset.name))


def load_model(path):
    # Rebuild the architecture and recover the same input scaling used in training.
    with np.load(path, allow_pickle=False) as values:
        model = MLP(tuple(int(value) for value in values["layers"]), str(values["task"]), float(values["regularization"]))
        return model, values["parameters"].copy(), values["mean"].copy(), values["scale"].copy()


def run_pair(name, seed, options, destination):
    destination = Path(destination)
    # Both methods share the dataset split, architecture, objective and initial vector.
    dataset = load_dataset(name, seed)
    model = MLP(dataset.layers, dataset.task)
    # Use a separate deterministic seed for initialization.
    initial = model.initialize(seed + 10000)
    fingerprint = hashlib.sha256(initial.tobytes()).hexdigest()
    features, targets = dataset.split("train")
    function = lambda parameters: model.loss_and_gradient(parameters, features, targets)
    # Warm up the loss and gradient routine outside the timed optimizer runs.
    for _ in range(5):
        function(initial)
    split_path = destination / "splits" / (name + "_seed_" + str(seed) + ".npz")
    split_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(split_path, train=dataset.train_indices, validation=dataset.validation_indices,
                        test=dataset.test_indices, mean=dataset.mean, scale=dataset.scale)
    # Vary which method runs first across seeds to reduce systematic timing effects.
    order = ("gd", "bfgs") if seed % 20 < 10 else ("bfgs", "gd")
    rows = []
    snapshots = []
    for order_index, method in enumerate(order):
        result = minimize(function, initial, method, options)
        folder = destination / "runs" / name / ("seed_" + str(seed)) / method
        folder.mkdir(parents=True, exist_ok=True)
        write_csv(folder / "history.csv", result.history)
        save_model(folder / "model.npz", model, result.parameters, initial, dataset)
        row = {"dataset": name, "seed": seed, "method": method, "order": order_index + 1,
               "parameters": model.parameter_count, "train_samples": len(dataset.train_indices),
               "validation_samples": len(dataset.validation_indices), "test_samples": len(dataset.test_indices),
               "initial_sha256": fingerprint, "initial_objective": result.history[0]["objective"], **result.summary()}
        # Score the final accepted model after training. Held-out scores are for evaluation.
        for split in ("train", "validation", "test"):
            split_features, split_targets = dataset.split(split)
            split_metrics = evaluate(model, result.parameters, split_features, split_targets)
            row.update({split + "_" + key: value for key, value in split_metrics.items()})
        row["target_objective"] = TARGETS[name]
        # Record the first accepted point that reached the reporting target.
        hits = [item for item in result.history if item["objective"] <= TARGETS[name]]
        row["target_reached"] = bool(hits)
        row["target_evaluations"] = hits[0]["evaluations"] if hits else None
        row["target_seconds"] = hits[0]["seconds"] if hits else None
        with (folder / "metrics.json").open("w", encoding="utf-8") as stream:
            json.dump(row, stream, indent=2, allow_nan=False)
        # Save test predictions with original features and row indices for inspection.
        test_features, test_targets = dataset.split("test")
        predictions = model.predict(result.parameters, test_features)
        prediction_rows = []
        for index, target, prediction in zip(dataset.test_indices, test_targets, predictions):
            item = {"sample_index": int(index), "target": float(target), "prediction": float(prediction)}
            item.update({"feature_" + str(i + 1): float(value) for i, value in enumerate(dataset.features[index])})
            prediction_rows.append(item)
        write_csv(folder / "test_predictions.csv", prediction_rows)
        # Use the latest accepted point available at each common evaluation budget.
        for budget in BUDGETS:
            if budget <= options.max_evaluations:
                incumbent = [item for item in result.history if item["evaluations"] <= budget][-1]
                snapshots.append({"dataset": name, "seed": seed, "method": method, "budget": budget,
                                  "objective": incumbent["objective"], "accepted_evaluations": incumbent["evaluations"]})
        rows.append(row)
        primary = "test_rmse" if model.task == "regression" else "test_accuracy"
        print(f"{name:10s} seed={seed:3d} {method:4s} J={result.value:.6f} {primary}={row[primary]:.4f} "
              f"calls={result.evaluations:4d} time={result.seconds:.3f}s {result.status}", flush=True)
    return rows, snapshots


def aggregate(rows):
    # Summarize the spread in scores and costs across seed-matched runs.
    summaries = []
    for name in dict.fromkeys(row["dataset"] for row in rows):
        for method in ("gd", "bfgs"):
            selected = [row for row in rows if row["dataset"] == name and row["method"] == method]
            summary = {"dataset": name, "method": method, "runs": len(selected),
                       "converged": sum(row["status"] == "gradient_tolerance" for row in selected),
                       "target_hits": sum(row["target_reached"] for row in selected)}
            keys = ["value", "gradient_norm", "iterations", "evaluations", "seconds"]
            keys += [key for key in selected[0] if key.startswith("test_") and key != "test_samples"]
            for key in keys:
                values = np.array([row[key] for row in selected], dtype=float)
                summary[key + "_mean"] = float(values.mean())
                summary[key + "_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
                summary[key + "_median"] = float(np.median(values))
            # Time and evaluations to the target are defined for successful target hits.
            for key in ("target_evaluations", "target_seconds"):
                reached = [row[key] for row in selected if row[key] is not None]
                summary[key + "_median"] = float(np.median(reached)) if reached else None
            summaries.append(summary)
    return summaries


def paired_comparisons(rows):
    # Calculate ratios and score differences within each dataset and seed pair.
    comparisons = []
    for name in dict.fromkeys(row["dataset"] for row in rows):
        pairs = {}
        for row in rows:
            if row["dataset"] == name:
                pairs.setdefault(row["seed"], {})[row["method"]] = row
        for seed, pair in pairs.items():
            left, right = pair["gd"], pair["bfgs"]
            metric = "test_rmse" if name == "regression" else "test_accuracy"
            comparisons.append({"dataset": name, "seed": seed,
                                "initialization_equal": left["initial_sha256"] == right["initial_sha256"],
                                "gd_over_bfgs_time": left["seconds"] / right["seconds"],
                                "gd_over_bfgs_evaluations": left["evaluations"] / right["evaluations"],
                                "gd_objective_minus_bfgs": left["value"] - right["value"],
                                "prediction_metric": metric,
                                "bfgs_metric_minus_gd": right[metric] - left[metric]})
    return comparisons


def write_summary_markdown(path, summaries, pairs):
    lines = ["# Numerical comparison results", "", "Each row summarizes paired runs on the same data split and initial weights.", "",
             "| Dataset | Method | Test score mean and SD | Objective mean | Median calls | Median seconds | Converged | Target reached |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for row in summaries:
        key = "test_rmse" if row["dataset"] == "regression" else "test_accuracy"
        score = f"{row[key + '_mean']:.4f} +/- {row[key + '_std']:.4f}"
        lines.append(f"| {row['dataset']} | {row['method'].upper()} | {score} | {row['value_mean']:.6f} | "
                     f"{row['evaluations_median']:.0f} | {row['seconds_median']:.4f} | "
                     f"{row['converged']}/{row['runs']} | {row['target_hits']}/{row['runs']} |")
    lines.extend(["", "Accuracy is reported for classification and RMSE for regression. SD describes variation across overlapping splits, not a confidence interval.",
                  "Timing covers optimization and history recording only. Data preparation, held-out scoring, model saving and plotting are excluded.", ""])
    for name in dict.fromkeys(item["dataset"] for item in pairs):
        selected = [item for item in pairs if item["dataset"] == name]
        # Aggregate the ratios already computed within pairs.
        ratio = np.median([item["gd_over_bfgs_time"] for item in selected])
        calls = np.median([item["gd_over_bfgs_evaluations"] for item in selected])
        lines.append(f"For {name}, median paired GD/BFGS ratios are {ratio:.2f} for time and {calls:.2f} for evaluations.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_suite(names, seeds, options, destination, make_plots=True):
    if len(set(seeds)) != len(seeds) or len(set(names)) != len(names):
        raise ValueError("Datasets and seeds must be unique.")
    destination = Path(destination)
    # Protect existing runs so results from separate experiments stay together.
    if (destination / "config.json").exists():
        raise FileExistsError("Output already contains an experiment. Select a different --output folder.")
    destination.mkdir(parents=True, exist_ok=True)
    # Store optimizer settings, data fingerprints and runtime details for reproduction.
    config = {"datasets": list(names), "seeds": list(seeds), "options": asdict(options),
              "regularization": 1e-4, "target_objectives": TARGETS, "data_seed": 2026,
              "split_fractions": [0.6, 0.2, 0.2], "initialization_seed_offset": 10000,
              "python": sys.version, "numpy": np.__version__, "platform": platform.platform(),
              "processor": platform.processor(), "thread_policy": "One thread requested for BLAS and OpenMP before importing NumPy",
              "selection": "Final accepted iterate; validation and test are never used for model selection",
              "order": "GD first when seed modulo 20 is below 10, otherwise BFGS first"}
    config["data_sha256"] = {}
    for name in names:
        raw_features, raw_targets, *_ = load_raw(name)
        config["data_sha256"][name] = hashlib.sha256(raw_features.tobytes() + raw_targets.tobytes()).hexdigest()
    (destination / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    rows, snapshots = [], []
    for name in names:
        for seed in seeds:
            pair_rows, pair_snapshots = run_pair(name, seed, options, destination)
            rows.extend(pair_rows)
            snapshots.extend(pair_snapshots)
            # Save completed pairs immediately so a partial run can be inspected.
            write_csv(destination / "raw_results.csv", rows)
    summaries = aggregate(rows)
    comparisons = paired_comparisons(rows)
    write_csv(destination / "summary.csv", summaries)
    write_csv(destination / "paired_comparisons.csv", comparisons)
    write_csv(destination / "budget_comparison.csv", snapshots)
    write_summary_markdown(destination / "SUMMARY.md", summaries, comparisons)
    if make_plots:
        # Load plotting only for runs that request figures.
        from .plots import generate_plots
        generate_plots(destination)
    print("Results saved to " + str(destination.resolve()), flush=True)
    return rows
