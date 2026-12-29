# Project 37 — Mortgage Default Prediction

A reproducible synthetic-data project using Apache Spark, PySpark MLlib Logistic Regression, Parquet output, and Matplotlib.

## Data and target definition

- `data/mortgage_applications.csv`: application-time borrower and loan attributes.
- `data/repayment_history.csv`: repayment outcome fields and the binary `default` label.
- `default=1` means default; `default=0` means no default.

The repayment fields (`missed_payments`, `days_past_due`) are deliberately not used as model features. They are post-application information and would leak the outcome into a model intended to assess an application.

The generator creates 10,000 synthetic loans and injects missing values in income and credit score. These are simulated educational data, not real borrower records or a credit-risk benchmark.

## Run on the existing Spark Docker cluster

Copy/unzip this project into `~/spark-docker/workspace/mortgage-project`.

1. Generate data on your Mac:

```bash
cd ~/spark-docker/workspace/mortgage-project
python3 generate_data.py
```

2. Run the Spark job inside the Spark master container:

```bash
docker exec spark-master /opt/spark/bin/spark-submit \
  --master spark://spark-master:7077 \
  /workspace/mortgage-project/mortgage_prediction.py
```

The script uses Spark MLlib already bundled with the Spark distribution. It writes:
- `output/logistic_regression_model/`
- `output/test_predictions/` (Parquet)
- `output/income_risk_summary/` (CSV directory)
- `output/default_probability_by_income.png` (if Matplotlib is available in the container)

## Notes

- The script imputes numeric missing values with training-set medians as part of a Spark ML Pipeline.
- Occupation and home ownership are indexed and one-hot encoded.
- A seeded random 80/20 split is used.
- Accuracy and ROC AUC are reported. For imbalanced default data, AUC and class-specific precision/recall should be considered alongside accuracy.
- The income visualization compares average predicted default probability with observed default rate for income bands in the held-out test set.
