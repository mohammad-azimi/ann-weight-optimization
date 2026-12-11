from dataclasses import dataclass

import numpy as np


def sigmoid(values):
    # Use equivalent expressions on each side of zero to keep exp bounded.
    result = np.empty_like(values, dtype=float)
    positive = values >= 0
    result[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
    exponent = np.exp(values[~positive])
    result[~positive] = exponent / (1.0 + exponent)
    return result


# A fully connected network with tanh hidden units and a task-specific output.
@dataclass(frozen=True)
class MLP:
    layers: tuple
    task: str
    regularization: float = 1e-4

    def __post_init__(self):
        # Check that the output size agrees with the loss and prediction rules.
        if len(self.layers) < 2 or any(size < 1 for size in self.layers):
            raise ValueError("Layer sizes must be positive.")
        if self.task not in {"binary", "multiclass", "regression"}:
            raise ValueError("Unknown prediction task.")
        if self.task in {"binary", "regression"} and self.layers[-1] != 1:
            raise ValueError("This task requires one output neuron.")
        if self.task == "multiclass" and self.layers[-1] < 2:
            raise ValueError("Multiclass classification requires at least two outputs.")
        if self.regularization < 0:
            raise ValueError("Regularization must be nonnegative.")

    @property
    def parameter_count(self):
        # Each pair of layers contributes left * right weights and right biases.
        return sum((left + 1) * right for left, right in zip(self.layers[:-1], self.layers[1:]))

    def initialize(self, seed):
        # A local seed makes the starting vector reproducible for both optimizers.
        generator = np.random.default_rng(seed)
        parts = []
        for left, right in zip(self.layers[:-1], self.layers[1:]):
            # Xavier uniform scales the weights using both layer widths.
            bound = np.sqrt(6.0 / (left + right))
            parts.extend([generator.uniform(-bound, bound, (left, right)).ravel(), np.zeros(right)])
        return np.concatenate(parts)

    def unpack(self, parameters):
        # Restore each weight matrix and bias vector from the flat optimizer vector.
        if len(parameters) != self.parameter_count:
            raise ValueError("Incorrect parameter vector length.")
        layers = []
        offset = 0
        for left, right in zip(self.layers[:-1], self.layers[1:]):
            weight_count = left * right
            weights = parameters[offset:offset + weight_count].reshape(left, right)
            offset += weight_count
            biases = parameters[offset:offset + right]
            offset += right
            layers.append((weights, biases))
        return layers

    def forward(self, parameters, features):
        # Keep each layer's activations so backpropagation can reuse the forward pass.
        weights = self.unpack(parameters)
        activations = [np.asarray(features, dtype=float)]
        for index, (matrix, bias) in enumerate(weights):
            # Rows are samples. The bias vector is broadcast across those rows.
            values = activations[-1] @ matrix + bias
            # The output stays linear here. The task determines how to use it.
            activations.append(np.tanh(values) if index < len(weights) - 1 else values)
        return activations

    def loss_and_gradient(self, parameters, features, targets):
        activations = self.forward(parameters, features)
        logits = activations[-1]
        # Divide the output delta by the batch size to differentiate the mean loss.
        sample_count = len(features)
        if self.task == "binary":
            expected = np.asarray(targets).reshape(-1, 1)
            # Compute binary cross-entropy directly from the logits using logaddexp.
            data_loss = np.mean(np.logaddexp(0.0, logits) - expected * logits)
            delta = (sigmoid(logits) - expected) / sample_count
        elif self.task == "multiclass":
            expected = np.asarray(targets, dtype=int).ravel()
            # Shift each row before exponentiating to keep softmax numerically stable.
            shifted = logits - logits.max(axis=1, keepdims=True)
            log_normalizer = np.log(np.exp(shifted).sum(axis=1, keepdims=True))
            log_probabilities = shifted - log_normalizer
            data_loss = -np.mean(log_probabilities[np.arange(sample_count), expected])
            delta = np.exp(log_probabilities)
            # Subtract one at each true class to obtain probabilities minus one-hot labels.
            delta[np.arange(sample_count), expected] -= 1.0
            delta /= sample_count
        else:
            difference = logits - np.asarray(targets).reshape(-1, 1)
            # The factor 1/2 cancels the 2 when differentiating the squared residual.
            data_loss = 0.5 * np.mean(difference ** 2)
            delta = difference / sample_count
        layers = self.unpack(parameters)
        # L2 regularization penalizes the weight matrices and leaves the biases free.
        penalty = 0.5 * self.regularization * sum(np.sum(matrix ** 2) for matrix, _ in layers)
        gradient_parts = [None] * len(layers)
        # Backpropagate from the output layer toward the input layer.
        for index in range(len(layers) - 1, -1, -1):
            matrix, _ = layers[index]
            # Multiply by the previous activations for dJ/dW. Sum delta for dJ/db.
            weight_gradient = activations[index].T @ delta + self.regularization * matrix
            bias_gradient = delta.sum(axis=0)
            gradient_parts[index] = np.concatenate([weight_gradient.ravel(), bias_gradient])
            if index:
                # Apply the chain rule through the weights and tanh'(z) = 1 - tanh(z)^2.
                delta = (delta @ matrix.T) * (1.0 - activations[index] ** 2)
        # Match the order of the parameter vector so each gradient entry updates its parameter.
        return float(data_loss + penalty), np.concatenate(gradient_parts)

    def predict_proba(self, parameters, features):
        logits = self.forward(parameters, features)[-1]
        if self.task == "binary":
            # Return a column for each binary class so classification can use argmax.
            positive = sigmoid(logits).ravel()
            return np.column_stack([1.0 - positive, positive])
        if self.task == "multiclass":
            exponent = np.exp(logits - logits.max(axis=1, keepdims=True))
            return exponent / exponent.sum(axis=1, keepdims=True)
        raise ValueError("Regression does not produce class probabilities.")

    def predict(self, parameters, features):
        # Regression returns a continuous value. Classification returns a class index.
        if self.task == "regression":
            return self.forward(parameters, features)[-1].ravel()
        return self.predict_proba(parameters, features).argmax(axis=1)
