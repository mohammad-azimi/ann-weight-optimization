# Numerical comparison results

Each row summarizes paired runs on the same data split and initial weights.

| Dataset | Method | Test score mean and SD | Objective mean | Median calls | Median seconds | Converged | Target reached |
| --- | --- | --- | --- | --- | --- | --- | --- |
| xor | GD | 0.9738 +/- 0.0238 | 0.043913 | 4000 | 0.3793 | 0/10 | 10/10 |
| xor | BFGS | 0.9738 +/- 0.0218 | 0.044891 | 269 | 0.0366 | 10/10 | 10/10 |
| iris | GD | 0.9500 +/- 0.0360 | 0.010690 | 4000 | 0.2909 | 0/10 | 10/10 |
| iris | BFGS | 0.9533 +/- 0.0281 | 0.008282 | 298 | 0.0433 | 10/10 | 10/10 |
| regression | GD | 0.2107 +/- 0.0198 | 0.024202 | 4000 | 0.2866 | 0/10 | 0/10 |
| regression | BFGS | 0.0540 +/- 0.0051 | 0.003226 | 1088 | 0.1207 | 10/10 | 10/10 |

Accuracy is reported for classification and RMSE for regression. SD describes variation across overlapping splits, not a confidence interval.
Timing covers optimization and history recording only. Data preparation, held-out scoring, model saving and plotting are excluded.

For xor, median paired GD/BFGS ratios are 10.04 for time and 14.89 for evaluations.
For iris, median paired GD/BFGS ratios are 7.02 for time and 13.45 for evaluations.
For regression, median paired GD/BFGS ratios are 2.34 for time and 3.68 for evaluations.
