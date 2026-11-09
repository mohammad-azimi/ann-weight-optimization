# Working Task Formulation

Implement two numerical optimization methods for determining the synaptic weights of an artificial neural network. Organize the training algorithm into separate subroutines, including backpropagation. Compare the numerical efficiency of the two methods and the prediction quality of the resulting networks.

The term "synaptic weights" is consistent with standard neural network terminology. It refers to the connection coefficients that are adjusted during training. Biases are included in the optimization vector.

The brief does not identify two compulsory methods, a programming language, an architecture or a dataset. This project selects Python, full batch gradient descent and BFGS, with a common analytical backpropagation routine and strong Wolfe line search. BFGS is a quasi Newton method using gradients and an approximate inverse Hessian. It is not plain Newton's method and does not require exact second derivatives.

The experiment uses binary classification, multiclass classification and regression. Efficiency is assessed through objective and gradient evaluations, accepted updates, measured time, gradient convergence and calls to fixed objective targets. Network prediction is assessed on held out data. Both methods receive the same initial weights, partitions, scaling, regularization and computational allowance.

This is the working interpretation of the short task description. A more specific written instruction from the teacher can supersede the selected methods or scope.
