from pyspark.sql import SparkSession, functions as F

spark = (
    SparkSession.builder
    .appName("COEN876_Conflict_Scope_Analysis")
    .master("local[2]")
    .config("spark.driver.memory", "2g")
    .config("spark.sql.shuffle.partitions", "2")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

df = spark.read.parquet(
    "data/processed/exact_conflict_records"
)

feature_columns = [
    c for c in df.columns
    if c not in ["source_file", "Label"]
]

# Check whether conflicting labels occur within individual files.
within_file = (
    df.groupBy(*(feature_columns + ["source_file"]))
    .agg(
        F.countDistinct("Label").alias("label_count"),
        F.count("*").alias("records"),
        F.collect_set("Label").alias("labels")
    )
    .filter(F.col("label_count") > 1)
)

print("\n========== WITHIN-FILE CONFLICTS ==========")
print("Conflicting feature groups within files:",
      f"{within_file.count():,}")

within_file.groupBy("source_file").agg(
    F.count("*").alias("conflict_groups"),
    F.sum("records").alias("affected_records")
).show(20, truncate=False)

print("\n========== SAMPLE CONFLICTING RECORDS ==========")

df.select(
    "source_file",
    "Timestamp",
    "Flow Duration",
    "Tot Fwd Pkts",
    "Tot Bwd Pkts",
    "Flow Byts/s",
    "Flow Pkts/s",
    "Label"
).orderBy("source_file").show(20, truncate=False)

spark.stop()
