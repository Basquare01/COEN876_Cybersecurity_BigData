

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, count, when, isnan, trim, upper
)
from pathlib import Path

spark = (
    SparkSession.builder
    .appName("COEN876_Dataset_Profiling")
    .master("local[2]")
    .config("spark.driver.memory", "2g")
    .config("spark.sql.shuffle.partitions", "4")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

data_path = "data/raw/*.csv"

print("\n========== DATASET PROFILING ==========\n")

df = (
    spark.read
    .option("header", True)
    .option("inferSchema", True)
    .option("mode", "PERMISSIVE")
    .csv(data_path)
)

print("TOTAL RECORDS:", df.count())
print("TOTAL COLUMNS:", len(df.columns))

print("\n========== COLUMN NAMES ==========\n")

for column in df.columns:
    print(column)

print("\n========== DATA TYPES ==========\n")
df.printSchema()

print("\n========== SAMPLE RECORDS ==========\n")
df.show(5, truncate=50)

print("\n========== LABEL DISTRIBUTION ==========\n")

label_col = next(
    (c for c in df.columns if c.strip().lower() == "label"),
    None
)

if label_col:
    df.groupBy(label_col).count().orderBy(
        col("count").desc()
    ).show(100, truncate=False)
else:
    print("Label column not found.")

print("\n========== NULL VALUE ANALYSIS ==========\n")

null_counts = df.select([
    count(
        when(
            col(c).isNull() |
            (trim(col(c).cast("string")) == ""),
            c
        )
    ).alias(c)
    for c in df.columns
])

null_counts.show(truncate=False)

spark.stop()

print("\nDATASET PROFILING COMPLETED.")
