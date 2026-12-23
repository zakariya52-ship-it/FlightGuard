
import os
import sys

os.environ["SPARK_HOME"] = "/usr/local/spark"

sys.path.extend([
    "/usr/local/spark/python/lib/pyspark.zip",
    "/usr/local/spark/python/lib/py4j-0.10.9.7-src.zip",
    "/src"
])

from pyspark.sql import SparkSession
from ml_pipeline.ingestion.flight_reader import read_flights
from ml_pipeline.preprocessing.cleaning import clean_flights
from ml_pipeline.ingestion.parquet_writer import write_parquet

spark = (
    SparkSession.builder
    .master("local[2]")
    .appName("FlightGuard-Final-Cleaning")
    .config("spark.sql.shuffle.partitions", "8")
    .getOrCreate()
)

try:
    for year in [2005, 2006, 2007, 2008]:
        print(f"\n===== YEAR {year} =====", flush=True)

        df = read_flights(spark, year)
        before = df.count()

        cleaned = clean_flights(df)
        after = cleaned.count()

        print(f"Rows before: {before}", flush=True)
        print(f"Rows after: {after}", flush=True)
        print(f"Rows removed: {before - after}", flush=True)

        output = f"/data/flights/parquet_final/{year}"

        write_parquet(
            cleaned,
            output,
            mode="overwrite",
            partition_by=None
        )

finally:
    spark.stop()
