from dataclasses import dataclass
from pathlib import Path

import numpy as np


# Resolve the bundled data relative to the project so loading works from any directory.
DATA_DIRECTORY = Path(__file__).resolve().parents[1] / "data"
DATASETS = ("xor", "iris", "regression")


@dataclass
class Dataset:
    name: str
    task: str
    layers: tuple
    features: np.ndarray
    targets: np.ndarray
    train_indices: np.ndarray
    validation_indices: np.ndarray
    test_indices: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    class_names: tuple

    def split(self, name):
        # All partitions use the center and scale fitted to the training set.
        indices = getattr(self, name + "_indices")
        return (self.features[indices] - self.mean) / self.scale, self.targets[indices]

    def transform(self, features):
        # Apply the same scaling when predicting from new input values.
        return (np.asarray(features) - self.mean) / self.scale


def load_raw(name):
    if name == "iris":
        # The CSV stores four feature columns followed by the species label.
        values = np.loadtxt(DATA_DIRECTORY / "iris.csv", delimiter=",", skiprows=1)
        return values[:, :4], values[:, 4].astype(int), "multiclass", (4, 8, 3), ("setosa", "versicolor", "virginica")
    # Keep the synthetic datasets fixed while the experiment varies their splits.
    generator = np.random.default_rng(2026)
    if name == "xor":
        features = generator.uniform(-1.0, 1.0, (600, 2))
        # Opposite signs give a negative product and belong to class 1.
        targets = (features[:, 0] * features[:, 1] < 0).astype(int)
        return features, targets, "binary", (2, 8, 1), ("same signs", "different signs")
    if name == "regression":
        features = generator.uniform(-3.0, 3.0, (400, 1))
        # Mix a sine wave and a linear trend, then add Gaussian observation noise.
        targets = np.sin(2.0 * features[:, 0]) + 0.3 * features[:, 0]
        targets += generator.normal(0.0, 0.05, len(features))
        return features, targets, "regression", (1, 12, 1), ()
    raise ValueError("Unknown dataset.")


def load_dataset(name, seed):
    features, targets, task, layers, class_names = load_raw(name)
    generator = np.random.default_rng(seed)
    # Split each class separately to retain class proportions, or shuffle all regression rows.
    groups = [np.arange(len(targets))] if task == "regression" else [np.flatnonzero(targets == value) for value in np.unique(targets)]
    partitions = [[], [], []]
    for group in groups:
        shuffled = generator.permutation(group)
        # Use 60 percent for training and 20 percent for validation, with the rest for testing.
        train_end = int(0.6 * len(group))
        validation_end = train_end + int(0.2 * len(group))
        for collection, values in zip(partitions, np.split(shuffled, [train_end, validation_end])):
            collection.extend(values.tolist())
    # Shuffle again to mix the classes inside each partition.
    train, validation, test = [generator.permutation(values).astype(int) for values in partitions]
    # Fitting the scaler on training rows keeps held-out information out of training.
    mean = features[train].mean(axis=0)
    scale = features[train].std(axis=0)
    # A constant feature becomes zero after centering and needs no rescaling.
    scale[scale == 0] = 1.0
    return Dataset(name, task, layers, features, targets, train, validation, test, mean, scale, class_names)
