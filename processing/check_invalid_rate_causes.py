
from pyspark.sql import SparkSession, functions as F

spark = (
    SparkSession.builder
    .appName("COEN876_Invalid_Rate_Cause")
    .master("local[2]")
    .config("spark.driver.memory", "2g")
    .config("spark.sql.shuffle.partitions", "2")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

df = spark.read.parquet("data/processed/normalized_parquet")

def invalid(column):
    x = F.trim(F.col(column)).cast("double")
    return (
        x.isNull()
        | F.isnan(x)
        | (x == float("inf"))
        | (x == float("-inf"))
    )

df = (
    df.withColumn("bytes_invalid", invalid("Flow Byts/s"))
      .withColumn("packets_invalid", invalid("Flow Pkts/s"))
      .withColumn(
          "duration",
          F.trim(F.col("Flow Duration")).cast("double")
      )
)

print("\n========== JOINT INVALIDITY ==========")

df.groupBy(
    "bytes_invalid", "packets_invalid"
).count().orderBy(
    "bytes_invalid", "packets_invalid"
).show(truncate=False)

print("\n========== FLOW DURATION OF AFFECTED RECORDS ==========")

df.filter(
    F.col("bytes_invalid") | F.col("packets_invalid")
).withColumn(
    "duration_category",
    F.when(F.col("duration").isNull(), "NULL")
     .when(F.isnan("duration"), "NaN")
     .when(F.col("duration") == 0, "ZERO")
     .when(F.col("duration") < 0, "NEGATIVE")
     .otherwise("POSITIVE")
).groupBy("duration_category").count().show(truncate=False)

print("\n========== INVALIDITY BY CLASS ==========")

df.filter(
    F.col("bytes_invalid") | F.col("packets_invalid")
).groupBy("Label").agg(
    F.count("*").alias("affected_records"),
    F.sum(
        F.when(F.col("duration") == 0, 1).otherwise(0)
    ).alias("zero_duration_records"),
    F.sum(
        F.when(F.col("duration") > 0, 1).otherwise(0)
    ).alias("positive_duration_records")
).orderBy(
    F.col("affected_records").desc()
).show(truncate=False)

spark.stop()
