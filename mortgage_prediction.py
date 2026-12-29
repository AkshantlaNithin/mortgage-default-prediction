from pathlib import Path
import argparse

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, when, avg, count, round as spark_round, vector_to_array
)
from pyspark.ml import Pipeline
from pyspark.ml.feature import Imputer, StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import (
    BinaryClassificationEvaluator, MulticlassClassificationEvaluator
)

def main():
    parser = argparse.ArgumentParser(description="Mortgage default prediction with Spark MLlib")
    parser.add_argument("--input", default="/workspace/mortgage-project/data")
    parser.add_argument("--output", default="/workspace/mortgage-project/output")
    args = parser.parse_args()

    input_dir = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    spark = (
        SparkSession.builder
        .appName("MortgageDefaultPrediction")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    print("\n[1/8] Loading mortgage application and repayment data...")
    applications = (
        spark.read.option("header", True).option("inferSchema", True)
        .csv(str(input_dir / "mortgage_applications.csv"))
    )
    repayment = (
        spark.read.option("header", True).option("inferSchema", True)
        .csv(str(input_dir / "repayment_history.csv"))
    )

    print(f"Applications: {applications.count():,}")
    print(f"Repayment rows: {repayment.count():,}")

    print("\n[2/8] Joining on loan_id and selecting application-time predictors...")
    data = applications.join(repayment.select("loan_id", "default"), "loan_id", "inner")
    data = data.select(
        "loan_id", "age", "income", "credit_score", "employment_years",
        "occupation", "home_ownership", "loan_amount", "interest_rate",
        "loan_term", col("default").cast("double").alias("label")
    )

    print("\n[3/8] Missing-value overview...")
    data.select(
        *[
            spark_round(
                (count(when(col(c).isNull(), c)) / count("*")) * 100, 2
            ).alias(c + "_missing_pct")
            for c in ["income", "credit_score"]
        ]
    ).show(truncate=False)

    numeric_cols = [
        "age", "income", "credit_score", "employment_years",
        "loan_amount", "interest_rate", "loan_term"
    ]
    categorical_cols = ["occupation", "home_ownership"]

    print("\n[4/8] Building preprocessing and Logistic Regression pipeline...")
    imputed_cols = [c + "_imputed" for c in numeric_cols]
    imputer = Imputer(
        inputCols=numeric_cols,
        outputCols=imputed_cols,
        strategy="median"
    )

    indexers = [
        StringIndexer(
            inputCol=c,
            outputCol=c + "_index",
            handleInvalid="keep"
        )
        for c in categorical_cols
    ]
    encoder = OneHotEncoder(
        inputCols=[c + "_index" for c in categorical_cols],
        outputCols=[c + "_ohe" for c in categorical_cols],
        handleInvalid="keep"
    )

    assembler_inputs = imputed_cols + [c + "_ohe" for c in categorical_cols]
    assembler = VectorAssembler(
        inputCols=assembler_inputs,
        outputCol="features",
        handleInvalid="keep"
    )

    logistic = LogisticRegression(
        featuresCol="features",
        labelCol="label",
        probabilityCol="probability",
        predictionCol="prediction",
        maxIter=80,
        regParam=0.05,
        elasticNetParam=0.0
    )

    pipeline = Pipeline(stages=[imputer] + indexers + [encoder, assembler, logistic])

    print("\n[5/8] Splitting data into training and test sets...")
    train, test = data.randomSplit([0.8, 0.2], seed=37)
    print(f"Training rows: {train.count():,}")
    print(f"Test rows: {test.count():,}")

    print("\n[6/8] Training Logistic Regression...")
    model = pipeline.fit(train)
    predictions = model.transform(test).cache()

    print("\n[7/8] Evaluating model...")
    accuracy_eval = MulticlassClassificationEvaluator(
        labelCol="label", predictionCol="prediction", metricName="accuracy"
    )
    auc_eval = BinaryClassificationEvaluator(
        labelCol="label", rawPredictionCol="rawPrediction",
        metricName="areaUnderROC"
    )

    accuracy = accuracy_eval.evaluate(predictions)
    auc = auc_eval.evaluate(predictions)
    print(f"Accuracy: {accuracy:.4f}")
    print(f"ROC AUC:  {auc:.4f}")

    print("\nConfusion matrix (actual label rows, predicted label columns):")
    predictions.groupBy("label", "prediction").count().orderBy("label", "prediction").show()

    print("\nSample predictions:")
    predictions.select(
        "loan_id", "label", "prediction", "probability"
    ).show(10, truncate=False)

    print("\nSaving trained model and test predictions...")
    model.write().overwrite().save(str(output_dir / "logistic_regression_model"))
    (
        predictions.select("loan_id", "label", "prediction", "probability")
        .write.mode("overwrite").parquet(str(output_dir / "test_predictions"))
    )

    print("\n[8/8] Preparing default-probability-by-income visualization...")
    scored = predictions.withColumn(
        "default_probability", vector_to_array(col("probability"))[1]
    )
    income_bands = (
        scored.withColumn(
            "income_band",
            when(col("income_imputed") < 40000, "Under $40k")
            .when(col("income_imputed") < 70000, "$40k–$69,999")
            .when(col("income_imputed") < 100000, "$70k–$99,999")
            .when(col("income_imputed") < 150000, "$100k–$149,999")
            .otherwise("$150k+")
        )
        .groupBy("income_band")
        .agg(
            spark_round(avg("default_probability"), 4).alias("avg_default_probability"),
            spark_round(avg("label"), 4).alias("observed_default_rate"),
            count("*").alias("borrowers")
        )
    )

    income_order = ["Under $40k", "$40k–$69,999", "$70k–$99,999", "$100k–$149,999", "$150k+"]
    rows = {r["income_band"]: r.asDict() for r in income_bands.collect()}
    ordered_rows = [rows[k] for k in income_order if k in rows]

    # Save aggregated values as CSV through Spark as well.
    income_bands.write.mode("overwrite").option("header", True).csv(
        str(output_dir / "income_risk_summary")
    )

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        labels = [r["income_band"] for r in ordered_rows]
        predicted = [float(r["avg_default_probability"]) for r in ordered_rows]
        observed = [float(r["observed_default_rate"]) for r in ordered_rows]

        x = list(range(len(labels)))
        width = 0.36
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.bar([i - width / 2 for i in x], predicted, width, label="Average predicted default probability")
        ax.bar([i + width / 2 for i in x], observed, width, label="Observed default rate")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=15, ha="right")
        ax.set_ylabel("Default probability / rate")
        ax.set_ylim(0, 1)
        ax.set_title("Mortgage Default Risk Across Income Levels")
        ax.legend()
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(str(output_dir / "default_probability_by_income.png"), dpi=160)
        plt.close(fig)
        print(f"Chart saved to: {output_dir / 'default_probability_by_income.png'}")
    except ImportError:
        print("Matplotlib is not installed in the Spark container.")
        print("Install it or use the saved income_risk_summary output to plot locally.")

    print("\nIncome risk summary:")
    income_bands.orderBy("income_band").show(truncate=False)

    print("\nProject completed.")
    print(f"Outputs: {output_dir}")
    spark.stop()

if __name__ == "__main__":
    main()
