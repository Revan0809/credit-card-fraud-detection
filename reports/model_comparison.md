# Model Comparison

| model               | strategy       |   precision |   recall |     f1 |   roc_auc |   avg_precision |
|:--------------------|:---------------|------------:|---------:|-------:|----------:|----------------:|
| XGBoost             | class-weighted |      0.883  |   0.8469 | 0.8646 |    0.9652 |          0.8753 |
| Random Forest       | class-weighted |      0.96   |   0.7347 | 0.8324 |    0.9575 |          0.8624 |
| Random Forest       | SMOTE          |      0.8125 |   0.7959 | 0.8041 |    0.9717 |          0.8699 |
| XGBoost             | SMOTE          |      0.7311 |   0.8878 | 0.8018 |    0.9792 |          0.8774 |
| Logistic Regression | class-weighted |      0.061  |   0.9184 | 0.1144 |    0.9722 |          0.7159 |
| Logistic Regression | SMOTE          |      0.058  |   0.9184 | 0.1092 |    0.9699 |          0.7249 |
