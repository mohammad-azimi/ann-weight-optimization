import argparse
import csv
from pathlib import Path

import numpy as np

from annopt.experiment import load_model


def main():
    parser = argparse.ArgumentParser(description="Predict using a saved neural network and its training scaler.")
    parser.add_argument("--model", required=True, type=Path)
    # A list of values represents one sample. A CSV can contain multiple samples.
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--values", nargs="+", type=float)
    group.add_argument("--input", type=Path)
    parser.add_argument("--skip-header", action="store_true")
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    model, parameters, mean, scale = load_model(arguments.model)
    if arguments.values is not None:
        features = np.asarray(arguments.values).reshape(1, -1)
    else:
        features = np.loadtxt(arguments.input, delimiter=",", skiprows=int(arguments.skip_header), ndmin=2)
    if features.shape[1] != model.layers[0] or not np.all(np.isfinite(features)):
        parser.error("Inputs must contain the expected number of finite feature values.")
    # Standardize raw inputs with the saved training statistics for this model.
    transformed = (features - mean) / scale
    predictions = model.predict(parameters, transformed)
    rows = [{"sample": index, "prediction": float(value)} for index, value in enumerate(predictions)]
    # Include the probability assigned to every class when predicting class labels.
    if model.task != "regression":
        probabilities = model.predict_proba(parameters, transformed)
        for row, probability in zip(rows, probabilities):
            row.update({"probability_" + str(index): float(value) for index, value in enumerate(probability)})
    if arguments.output:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        with arguments.output.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print("Predictions saved to " + str(arguments.output.resolve()))
    else:
        for row in rows:
            print(row)


if __name__ == "__main__":
    main()
