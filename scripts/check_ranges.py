import os
import sys

os.environ["SPARK_HOME"] = "/usr/local/spark"
sys.path.extend([
    "/usr/local/spark/python/lib/pyspark.zip",
    "/usr/local/spark/python/lib/py4j-0.10.9.7-src.zip",
    "/src"
])

from pyspark.sql import SparkSession, functions as F

spark = SparkSession.builder.master("local[2]").appName("ranges").getOrCreate()

for y in [2005, 2006, 2007, 2008]:
    df = spark.read.parquet(f"/data/flights/parquet_clean/{y}")
    r = df.agg(
        F.min("Distance"), F.max("Distance"),
        F.min("CRSElapsedTime"), F.max("CRSElapsedTime"),
        F.min("CRSDepTime"), F.max("CRSDepTime"),
        F.min("CRSArrTime"), F.max("CRSArrTime"),
        F.min("ArrDelay"), F.max("ArrDelay"),
        F.countDistinct("Month"),
    ).first()
    print(y, list(r), flush=True)

spark.stop()