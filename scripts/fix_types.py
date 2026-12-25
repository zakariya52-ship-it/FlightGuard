import os
import sys

os.environ["SPARK_HOME"] = "/usr/local/spark"
sys.path.extend([
    "/usr/local/spark/python/lib/pyspark.zip",
    "/usr/local/spark/python/lib/py4j-0.10.9.7-src.zip",
    "/src"
])

from pyspark.sql import SparkSession, functions as F

spark = SparkSession.builder.master("local[2]").appName("fix-types").getOrCreate()

for y in [2005, 2006, 2007, 2008]:
    df = spark.read.parquet(f"/data/flights/parquet_final/{y}")
    df = (df.withColumn("ArrDelay", F.col("ArrDelay").cast("int"))
            .withColumn("CRSElapsedTime", F.col("CRSElapsedTime").cast("int")))
    out_path = f"/data/flights/parquet_clean/{y}"
    df.write.mode("overwrite").parquet(out_path)

    out = spark.read.parquet(out_path)
    s = out.agg(
        F.count("*").alias("n"),
        F.sum(F.col("ArrDelay").isNull().cast("int")).alias("null_arr"),
        F.sum(F.col("CRSElapsedTime").isNull().cast("int")).alias("null_crs"),
        F.sum("Cancelled").alias("cancelled"),
        F.sum("Diverted").alias("diverted"),
        F.avg((F.col("ArrDelay") >= 15).cast("int")).alias("delay_rate"),
    ).first()
    print(y, "rows:", s["n"], "| null ArrDelay:", s["null_arr"],
          "| null CRSElapsed:", s["null_crs"], "| cancelled:", s["cancelled"],
          "| diverted:", s["diverted"], "| delay rate:", round(s["delay_rate"], 4),
          flush=True)

out.printSchema()
spark.stop()