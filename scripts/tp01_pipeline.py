import argparse
import csv
import os
import sys
import time

os.environ["SPARK_HOME"] = "/usr/local/spark"
sys.path.extend([
    "/usr/local/spark/python/lib/pyspark.zip",
    "/usr/local/spark/python/lib/py4j-0.10.9.7-src.zip",
    "/src",
])

from pyspark.ml import Pipeline
from pyspark.ml.classification import (
    FMClassifier,
    LinearSVC,
    MultilayerPerceptronClassifier,
    NaiveBayes,
    RandomForestClassifier,
)
from pyspark.ml.evaluation import (
    BinaryClassificationEvaluator,
    MulticlassClassificationEvaluator,
)
from pyspark.ml.feature import MinMaxScaler, VectorAssembler
from pyspark.sql import SparkSession, functions as F
from pyspark.storagelevel import StorageLevel

from ml_pipeline.features.categorical import (
    CATEGORICAL_COLS,
    create_categorical_stages,
)
from ml_pipeline.features.feature_builder import create_feature_assembler
from ml_pipeline.features.numerical import NUMERIC_COLS, create_numerical_features
from ml_pipeline.training.data_split import split_data


RESULT_FIELDS = [
    "model",
    "sample_fraction",
    "train_rows",
    "test_rows",
    "train_delay_rate",
    "test_delay_rate",
    "feature_prep_seconds",
    "training_seconds",
    "AUC_ROC",
    "AUC_PR",
    "weighted_F1",
    "status",
    "error",
]


def make_feature_pipeline():
    numeric_assembler = VectorAssembler(
        inputCols=NUMERIC_COLS,
        outputCol="_numeric_raw",
        handleInvalid="keep",
    )

    scaler = MinMaxScaler(
        inputCol="_numeric_raw",
        outputCol="_numeric_scaled",
    )

    linear_assembler = VectorAssembler(
        inputCols=["_numeric_scaled"]
        + [f"{col}_vec" for col in CATEGORICAL_COLS],
        outputCol="features_lin",
        handleInvalid="keep",
    )

    stages = create_categorical_stages() + [
        numeric_assembler,
        scaler,
        create_feature_assembler(),
        linear_assembler,
    ]
    return Pipeline(stages=stages)


def save_results(path, rows):
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)

    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def get_stats(dataframe):
    row = dataframe.agg(
        F.count("*").alias("rows"),
        F.avg("label").alias("delay_rate"),
    ).first()

    return int(row["rows"]), float(row["delay_rate"] or 0.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-fraction", type=float, default=0.02)
    parser.add_argument(
        "--data-dir",
        default="/data/flights/parquet_clean",
    )
    parser.add_argument(
        "--output",
        default="/models/logs/tp01_three_models_metrics.csv",
    )
    args = parser.parse_args()

    if not 0 < args.sample_fraction <= 1:
        raise ValueError(
            "--sample-fraction must be greater than 0 and no more than 1."
        )

    years = [2005, 2006, 2007, 2008]
    year_paths = [
        os.path.join(args.data_dir, str(year))
        for year in years
    ]
    missing_paths = [path for path in year_paths if not os.path.isdir(path)]
    if missing_paths:
        raise FileNotFoundError(
            "The following year folders were not found inside Docker: "
            + ", ".join(missing_paths)
        )

    spark = (
        SparkSession.builder
        .master("local[4]")
        .appName("TP01-Three-Models")
        .config("spark.driver.memory", "2g")
        .config("spark.driver.maxResultSize", "512m")
        .config("spark.sql.shuffle.partitions", "32")
        .config("spark.sql.adaptive.enabled", "true")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    cached_frames = []

    try:
        print("Reading data for years 2005–2008...", flush=True)
        raw_df = spark.read.parquet(*year_paths)

        required_columns = [
            "Year",
            "Month",
            "DayofMonth",
            "DayOfWeek",
            "CRSDepTime",
            "CRSArrTime",
            "UniqueCarrier",
            "Origin",
            "Dest",
            "Distance",
            "CRSElapsedTime",
            "ArrDelay",
        ]
        missing_columns = [
            col for col in required_columns if col not in raw_df.columns
        ]
        if missing_columns:
            raise ValueError(
                "Missing required data columns: "
                + ", ".join(missing_columns)
            )

        data = create_numerical_features(raw_df)
        data = (
            data.withColumn("Year", F.col("Year").cast("int"))
            .withColumn("label", F.col("label").cast("double"))
        )

        train_raw, test_raw = split_data(data)

        train_sample = train_raw.sample(
            withReplacement=False,
            fraction=args.sample_fraction,
            seed=42,
        ).persist(StorageLevel.MEMORY_AND_DISK)

        test_sample = test_raw.sample(
            withReplacement=False,
            fraction=args.sample_fraction,
            seed=7,
        ).persist(StorageLevel.MEMORY_AND_DISK)

        cached_frames.extend([train_sample, test_sample])

        train_rows, train_rate = get_stats(train_sample)
        test_rows, test_rate = get_stats(test_sample)

        if train_rows == 0 or test_rows == 0:
            raise ValueError("The sample is empty; training cannot start.")

        print(
            f"Train: {train_rows:,} flights | "
            f"delay rate: {train_rate:.3f}",
            flush=True,
        )
        print(
            f"Test 2008: {test_rows:,} flights | "
            f"delay rate: {test_rate:.3f}",
            flush=True,
        )

        prep_start = time.perf_counter()
        feature_model = make_feature_pipeline().fit(train_sample)

        train_features = (
            feature_model.transform(train_sample)
            .select("label", "features_tree", "features_lin")
            .persist(StorageLevel.MEMORY_AND_DISK)
        )
        test_features = (
            feature_model.transform(test_sample)
            .select("label", "features_tree", "features_lin")
            .persist(StorageLevel.MEMORY_AND_DISK)
        )

        cached_frames.extend([train_features, test_features])
        train_features.count()
        test_features.count()

        train_sample.unpersist()
        test_sample.unpersist()

        feature_prep_seconds = round(time.perf_counter() - prep_start, 2)
        feature_count = train_features.select("features_lin").first()[0].size

        print(
            f"Feature preparation completed in "
            f"{feature_prep_seconds} seconds.",
            flush=True,
        )
        print("Starting training for the five models...", flush=True)

        models = [
            (
                "LinearSVC",
                LinearSVC(
                    labelCol="label",
                    featuresCol="features_lin",
                    maxIter=50,
                    regParam=0.01,
                ),
            ),
            (
                "NaiveBayes",
                NaiveBayes(
                    labelCol="label",
                    featuresCol="features_tree",
                    modelType="multinomial",
                    smoothing=1.0,
                ),
            ),
            (
                "RandomForest",
                RandomForestClassifier(
                    labelCol="label",
                    featuresCol="features_tree",
                    numTrees=40,
                    maxDepth=8,
                    maxBins=400,
                    subsamplingRate=0.7,
                    maxMemoryInMB=256,
                    seed=42,
                ),
            ),
            (
                "MLP",
                MultilayerPerceptronClassifier(
                    labelCol="label",
                    featuresCol="features_lin",
                    layers=[feature_count, 16, 2],
                    maxIter=60,
                    blockSize=256,
                    seed=42,
                ),
            ),
            (
                "FMClassifier",
                FMClassifier(
                    labelCol="label",
                    featuresCol="features_lin",
                    factorSize=4,
                    maxIter=50,
                    stepSize=0.05,
                    seed=42,
                ),
            ),
        ]
        models = models[:3]
        roc_evaluator = BinaryClassificationEvaluator(
            labelCol="label",
            rawPredictionCol="rawPrediction",
            metricName="areaUnderROC",
        )
        pr_evaluator = BinaryClassificationEvaluator(
            labelCol="label",
            rawPredictionCol="rawPrediction",
            metricName="areaUnderPR",
        )
        f1_evaluator = MulticlassClassificationEvaluator(
            labelCol="label",
            predictionCol="prediction",
            metricName="f1",
        )

        results = []

        for name, estimator in models:
            print(f"\nTraining {name}...", flush=True)
            predictions = None
            training_seconds = ""

            try:
                start = time.perf_counter()
                fitted_model = estimator.fit(train_features)
                training_seconds = round(time.perf_counter() - start, 2)

                predictions = (
                    fitted_model.transform(test_features)
                    .select("label", "prediction", "rawPrediction")
                    .persist(StorageLevel.MEMORY_AND_DISK)
                )
                predictions.count()

                auc_roc = round(roc_evaluator.evaluate(predictions), 5)
                auc_pr = round(pr_evaluator.evaluate(predictions), 5)
                weighted_f1 = round(f1_evaluator.evaluate(predictions), 5)

                result = {
                    "model": name,
                    "sample_fraction": args.sample_fraction,
                    "train_rows": train_rows,
                    "test_rows": test_rows,
                    "train_delay_rate": round(train_rate, 5),
                    "test_delay_rate": round(test_rate, 5),
                    "feature_prep_seconds": feature_prep_seconds,
                    "training_seconds": training_seconds,
                    "AUC_ROC": auc_roc,
                    "AUC_PR": auc_pr,
                    "weighted_F1": weighted_f1,
                    "status": "OK",
                    "error": "",
                }

                print(
                    f"{name}: ROC-AUC={auc_roc:.5f}, "
                    f"PR-AUC={auc_pr:.5f}, "
                    f"weighted F1={weighted_f1:.5f}, "
                    f"training={training_seconds}s",
                    flush=True,
                )

            except Exception as error:
                result = {
                    "model": name,
                    "sample_fraction": args.sample_fraction,
                    "train_rows": train_rows,
                    "test_rows": test_rows,
                    "train_delay_rate": round(train_rate, 5),
                    "test_delay_rate": round(test_rate, 5),
                    "feature_prep_seconds": feature_prep_seconds,
                    "training_seconds": training_seconds,
                    "AUC_ROC": "",
                    "AUC_PR": "",
                    "weighted_F1": "",
                    "status": "FAILED",
                    "error": str(error).replace("\n", " ")[:1000],
                }
                print(f"{name} failed: {error}", flush=True)

            finally:
                if predictions is not None:
                    predictions.unpersist()

            results.append(result)
            save_results(args.output, results)

        print(f"\nMetrics comparison saved to: {args.output}", flush=True)

    finally:
        for dataframe in cached_frames:
            try:
                dataframe.unpersist()
            except Exception:
                pass
        spark.stop()


if __name__ == "__main__":
    main()