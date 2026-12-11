import numpy as np


def evaluate(model, parameters, features, targets):
    prediction = model.predict(parameters, features)
    # Score the predictions directly. RMSE and MAE are in units of the target.
    if model.task == "regression":
        residual = prediction - targets
        # R-squared compares squared errors with those of a mean-value prediction.
        denominator = np.sum((targets - np.mean(targets)) ** 2)
        return {"rmse": float(np.sqrt(np.mean(residual ** 2))),
                "mae": float(np.mean(np.abs(residual))),
                "r2": float(1.0 - np.sum(residual ** 2) / denominator) if denominator else 0.0}
    classes = model.layers[-1] if model.task == "multiclass" else 2
    confusion = np.zeros((classes, classes), dtype=int)
    # Accumulate repeated pairs with true labels on rows and predictions on columns.
    np.add.at(confusion, (targets.astype(int), prediction), 1)
    true_positive = np.diag(confusion)
    # The F1 denominator is the total number of actual and predicted cases per class.
    denominator = confusion.sum(axis=0) + confusion.sum(axis=1)
    f1 = np.divide(2.0 * true_positive, denominator, out=np.zeros(classes), where=denominator != 0)
    probabilities = model.predict_proba(parameters, features)
    # Clip true-class probabilities before taking logs to handle underflow to zero.
    cross_entropy = -np.mean(np.log(np.clip(probabilities[np.arange(len(targets)), targets.astype(int)], 1e-300, 1.0)))
    return {"accuracy": float(np.mean(prediction == targets)), "macro_f1": float(np.mean(f1)),
            "cross_entropy": float(cross_entropy)}
