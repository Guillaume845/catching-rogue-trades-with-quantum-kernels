**Compute time on the synthetic trades** (1499 training trades, 2908 after SMOTE-Tomek, 900 test trades), fit and score, one configuration, median of 3 runs

| Model | Laptop, simulated (s) | Kernel entries | Hardware estimate |
|---|---|---|---|
| Q-OCSVM, plain ZZ map | 0.13 | 2,471,851 | about 57 days |
| Q-OCSVM, tuned bandwidth | 0.12 | 2,471,851 | about 57 days |
| RBF OCSVM, tuned width | 0.07 |  |  |
| Isolation Forest | 0.38 |  |  |
| Q-OCSVM pseudo-labels + RF | 0.81 | 1,122,751 | about 26 days |
| QSVM (supervised) | 0.30 | 6,843,978 | about 158 days |
| RBF SVM (supervised) | 0.24 |  |  |
| Random forest (supervised) | 0.71 |  |  |

Hardware estimate: 10,000 shots per kernel entry at 5,000 shots per second, an order of magnitude only.
