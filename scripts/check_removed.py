import os
import sys
import glob
os.environ["SPARK_HOME"] = "/usr/local/spark"
sys.path.extend([
    "/usr/local/spark/python/lib/pyspark.zip",
    "/usr/local/spark/python/lib/py4j-0.10.9.7-src.zip",
    "/src"
])

from functools import reduce
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

FINAL = {2005: 6992821, 2006: 7003793, 2007: 7275258, 2008: 2319114}

spark = (SparkSession.builder.appName("check_removed")
         .master("local[2]")
         .config("spark.driver.memory", "2g")
         .config("spark.sql.shuffle.partitions", "8")
         .getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

files = sorted(glob.glob("/data/flights/raw/*.bz2"))
print("FILES:", files)

cols = ["Year", "Cancelled", "Diverted", "ArrDelay", "CRSDepTime", "CRSArrTime",
        "Distance", "CRSElapsedTime", "UniqueCarrier", "Origin", "Dest"]
df = spark.read.csv(files, header=True, nullValue="NA").select(*cols)
for c in ["Year", "Cancelled", "Diverted", "ArrDelay", "CRSDepTime",
          "CRSArrTime", "Distance", "CRSElapsedTime"]:
    df = df.withColumn(c, F.col(c).cast("int"))

subset = ["ArrDelay", "CRSDepTime", "CRSArrTime", "Distance",
          "CRSElapsedTime", "UniqueCarrier", "Origin", "Dest"]
any_null = reduce(lambda a, b: a | b, [F.col(c).isNull() for c in subset])
range_ok = (F.col("Distance").between(10, 5000)
            & F.col("CRSElapsedTime").between(10, 1000)
            & F.col("CRSDepTime").between(0, 2400)
            & F.col("CRSArrTime").between(0, 2400))
na_arr = F.col("ArrDelay").isNull()
canc = F.col("Cancelled") == 1
div = F.col("Diverted") == 1

def cnt(cond):
    return F.sum(F.when(cond, 1).otherwise(0))

res = (df.groupBy("Year").agg(
    F.count(F.lit(1)).alias("total"),
    cnt(na_arr).alias("na_arr"),
    cnt(na_arr & canc).alias("na_arr_cancelled"),
    cnt(na_arr & div & ~canc).alias("na_arr_diverted"),
    cnt(na_arr & ~canc & ~div).alias("na_arr_autre"),
    cnt(any_null & ~na_arr).alias("null_autres_cols"),
    cnt(~any_null & ~range_ok).alias("hors_intervalle"),
    cnt(~any_null & range_ok).alias("valides_avant_dedup"),
).orderBy("Year").collect())

for r in res:
    y = r["Year"]
    dup = r["valides_avant_dedup"] - FINAL.get(y, 0)
    print("RESULT", y,
          "| total", r["total"],
          "| NA ArrDelay", r["na_arr"],
          "(annules", r["na_arr_cancelled"],
          ", deviés", r["na_arr_diverted"],
          ", autres", r["na_arr_autre"], ")",
          "| NA autres cols", r["null_autres_cols"],
          "| hors intervalle", r["hors_intervalle"],
          "| valides", r["valides_avant_dedup"],
          "| doublons", dup)

spark.stop()