import argparse
import csv
import hashlib
import io
import json
import tokenize
from pathlib import Path

import numpy as np

from annopt.datasets import load_dataset, load_raw
from annopt.experiment import load_model
from annopt.metrics import evaluate


def main():
    parser = argparse.ArgumentParser(description="Independently recompute saved losses, metrics and experiment pairing.")
    parser.add_argument("--results", type=Path, default=Path("results/reference"))
    arguments = parser.parse_args()
    directory = arguments.results
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    with (directory / "raw_results.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    # Each dataset and seed should have one saved run per optimizer.
    expected = len(config["datasets"]) * len(config["seeds"]) * 2
    if len(rows) != expected:
        raise ValueError("Unexpected number of saved runs.")
    checks = {"runs": len(rows), "expected_runs": expected, "verified_initializations": 0,
              "consistent_objectives": 0, "consistent_test_metrics": 0,
              "valid_histories": 0, "valid_partitions": 0, "source_comments": [], "source_non_ascii": []}
    root = Path(__file__).resolve().parent
    # Record Python comment locations and check that project source is ASCII.
    for path in sorted(root.rglob("*.py")):
        if ".venv" in path.parts:
            continue
        source = path.read_text(encoding="utf-8")
        tokens = tokenize.generate_tokens(io.StringIO(source).readline)
        checks["source_comments"].extend(str(path.relative_to(root)) + ":" + str(token.start[0])
                                         for token in tokens if token.type == tokenize.COMMENT)
        if any(ord(character) > 127 for character in source):
            checks["source_non_ascii"].append(str(path.relative_to(root)))
    # Fingerprint the raw features and targets to detect any changes to the datasets.
    for name in config["datasets"]:
        features, targets, *_ = load_raw(name)
        fingerprint = hashlib.sha256(features.tobytes() + targets.tobytes()).hexdigest()
        if fingerprint != config["data_sha256"][name]:
            raise ValueError("Dataset fingerprint differs from the saved experiment.")
    for row in rows:
        name, seed, method = row["dataset"], int(row["seed"]), row["method"]
        folder = directory / "runs" / name / ("seed_" + str(seed)) / method
        dataset = load_dataset(name, seed)
        model, parameters, mean, scale = load_model(folder / "model.npz")
        np.testing.assert_array_equal(mean, dataset.mean)
        np.testing.assert_array_equal(scale, dataset.scale)
        if not np.all(np.isfinite(parameters)):
            raise ValueError("Saved model contains nonfinite parameters.")
        with np.load(folder / "model.npz", allow_pickle=False) as values:
            # Compare the saved initialization with the recorded hash and the regenerated vector.
            fingerprint = hashlib.sha256(values["initial_parameters"].tobytes()).hexdigest()
            if fingerprint != row["initial_sha256"]:
                raise ValueError("Initial parameter fingerprint is inconsistent.")
            np.testing.assert_array_equal(values["initial_parameters"], model.initialize(seed + config["initialization_seed_offset"]))
        checks["verified_initializations"] += 1
        # Recompute the final training objective, gradient norm and held-out scores.
        objective, gradient = model.loss_and_gradient(parameters, *dataset.split("train"))
        np.testing.assert_allclose(objective, float(row["value"]), rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(gradient), float(row["gradient_norm"]), rtol=1e-8, atol=1e-12)
        checks["consistent_objectives"] += 1
        for key, value in evaluate(model, parameters, *dataset.split("test")).items():
            np.testing.assert_allclose(value, float(row["test_" + key]), rtol=1e-10, atol=1e-12)
        checks["consistent_test_metrics"] += 1
        with (folder / "history.csv").open(newline="", encoding="utf-8") as stream:
            history = list(csv.DictReader(stream))
        # Check accepted objectives and counts. Rejected trials can raise the final call count.
        if not np.all(np.diff([float(item["objective"]) for item in history]) <= 1e-12):
            raise ValueError("Accepted objectives are not monotonic.")
        if not int(history[-1]["evaluations"]) <= int(row["evaluations"]) <= config["options"]["max_evaluations"]:
            raise ValueError("Evaluation counts are inconsistent.")
        if len(history) - 1 != int(row["iterations"]):
            raise ValueError("Iteration count is inconsistent.")
        checks["valid_histories"] += 1
        # Compare the saved split indices against the split generated with this seed.
        with np.load(directory / "splits" / (name + "_seed_" + str(seed) + ".npz"), allow_pickle=False) as values:
            for split in ("train", "validation", "test"):
                np.testing.assert_array_equal(values[split], getattr(dataset, split + "_indices"))
        checks["valid_partitions"] += 1
    # Numerical failures raise above. Comment locations are informational.
    checks["all_passed"] = not checks["source_non_ascii"]
    (directory / "audit.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    print(json.dumps(checks, indent=2))
    raise SystemExit(0 if checks["all_passed"] else 1)


if __name__ == "__main__":
    main()
