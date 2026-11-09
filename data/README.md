# Dataset Information

`iris.csv` contains 150 samples with four input measurements in centimeters and an integer class. Columns are sepal length, sepal width, petal length, petal width and class.

| Class | Species |
| --- | --- |
| 0 | Iris setosa |
| 1 | Iris versicolor |
| 2 | Iris virginica |

The data was exported from the corrected Iris distribution in `sklearn.datasets.load_iris`. Scikit learn is not needed to run the supplied project because the CSV is included.

Original dataset attribution: R. A. Fisher, Iris, UCI Machine Learning Repository, DOI 10.24432/C56C76.

- Dataset: https://archive.ics.uci.edu/dataset/53/iris
- Corrected distribution: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_iris.html

The continuous XOR and regression datasets are generated locally by `annopt/datasets.py` with a fixed NumPy random generator seed of 2026. Their exact formulas and all splitting rules are stated in the report. Training, validation and test membership is saved for each seed.
