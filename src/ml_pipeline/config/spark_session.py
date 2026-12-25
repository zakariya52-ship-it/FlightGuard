
from pyspark.sql import SparkSession


def create_spark_session(
    app_name: str = "FlightGuard",
) -> SparkSession:

    spark = (
        SparkSession.builder
        .appName(app_name)
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.sql.adaptive.enabled", "true")
        .getOrCreate()
    )

    return spark
