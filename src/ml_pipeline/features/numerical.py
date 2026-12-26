from pyspark.sql import functions as F
from pyspark.sql.functions import when, col

def create_numerical_features(df):
    df = spark.read.parquet("/data/flights/parquet_clean/*")
    df = df.withColumn(
        "dep_hour",
        F.floor(F.col("CRSDepTime") / 100)
    )

    df = df.withColumn(
        "arr_hour",
        F.floor(F.col("CRSArrTime") / 100)
    )

    df = df.withColumn(
        "month",
        F.col("Month")
    )

    df = df.withColumn(
        "dow",
        F.col("DayOfWeek")
    )

    df = df.withColumn(
        "day",
        F.col("DayofMonth")
    )
    df = df.withColumn(
        "label",
        when(col("ArrDelay") >= 15, 1).otherwise(0)
    )
    df = df.drop("ArrDelay", "Cancelled", "Diverted")
    return df


NUMERIC_COLS = [
    "Distance",
    "CRSElapsedTime",
    "dep_hour",
    "arr_hour",
    "month",
    "dow",
    "day"
]