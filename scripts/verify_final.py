import os
import sys

os.environ["SPARK_HOME"] = "/usr/local/spark"
sys.path.extend([
    "/usr/local/spark/python/lib/pyspark.zip",
    "/usr/local/spark/python/lib/py4j-0.10.9.7-src.zip",
    "/src"
])

from pyspark.sql import SparkSession

spark = SparkSession.builder.master("local[2]").appName("verify").getOrCreate()

for y in [2005, 2006, 2007, 2008]:
    df = spark.read.parquet(f"/data/flights/parquet_final/{y}")
    print(y, "rows:", df.count(), flush=True)

df.printSchema()
df.select("Month").distinct().orderBy("Month").show(20)
df.show(3)

spark.stop()