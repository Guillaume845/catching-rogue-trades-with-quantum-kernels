**Synthetic trades (3 % anomalies)**, 5 seeds, mean ± 95 % CI

| Model | Avg. precision | ROC AUC | F1 | MCC |
|---|---|---|---|---|
| Q-OCSVM, plain ZZ map | 0.346 ± 0.062 | 0.905 ± 0.010 | 0.437 ± 0.040 | 0.422 ± 0.044 |
| Q-OCSVM, tuned bandwidth | 0.352 ± 0.067 | 0.785 ± 0.079 | 0.463 ± 0.096 | 0.448 ± 0.098 |
| RBF OCSVM, tuned width | 0.438 ± 0.036 | 0.856 ± 0.053 | 0.474 ± 0.122 | 0.476 ± 0.095 |
| Isolation Forest | 0.337 ± 0.068 | 0.892 ± 0.022 | 0.375 ± 0.083 | 0.387 ± 0.074 |
| Q-OCSVM pseudo-labels + RF | 0.250 ± 0.057 | 0.894 ± 0.014 | 0.277 ± 0.142 | 0.273 ± 0.147 |
| QSVM (supervised) | 0.726 ± 0.079 | 0.972 ± 0.025 | 0.624 ± 0.074 | 0.619 ± 0.073 |
| RBF SVM (supervised) | 0.763 ± 0.049 | 0.985 ± 0.007 | 0.683 ± 0.052 | 0.678 ± 0.052 |
| Random forest (supervised) | 0.741 ± 0.047 | 0.986 ± 0.005 | 0.648 ± 0.091 | 0.652 ± 0.085 |

**Breast cancer (malignant = positive)**, 5 seeds, mean ± 95 % CI

| Model | Avg. precision | ROC AUC | F1 | MCC |
|---|---|---|---|---|
| Q-OCSVM, plain ZZ map | 0.488 ± 0.053 | 0.625 ± 0.042 | 0.562 ± 0.037 | 0.181 ± 0.106 |
| Q-OCSVM, tuned bandwidth | 0.458 ± 0.023 | 0.596 ± 0.033 | 0.524 ± 0.058 | 0.144 ± 0.123 |
| RBF OCSVM, tuned width | 0.528 ± 0.021 | 0.655 ± 0.035 | 0.540 ± 0.038 | 0.190 ± 0.055 |
| Isolation Forest | 0.519 ± 0.022 | 0.659 ± 0.022 | 0.578 ± 0.031 | 0.235 ± 0.062 |
| Q-OCSVM pseudo-labels + RF | 0.458 ± 0.084 | 0.569 ± 0.080 | 0.530 ± 0.055 | 0.150 ± 0.051 |
| QSVM (supervised) | 0.978 ± 0.009 | 0.983 ± 0.008 | 0.911 ± 0.030 | 0.860 ± 0.050 |
| RBF SVM (supervised) | 0.989 ± 0.004 | 0.992 ± 0.003 | 0.940 ± 0.012 | 0.906 ± 0.019 |
| Random forest (supervised) | 0.975 ± 0.016 | 0.982 ± 0.011 | 0.910 ± 0.026 | 0.858 ± 0.043 |
