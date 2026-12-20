from pyspark.sql import SparkSession, functions as F

spark = (
    SparkSession.builder
    .appName("COEN876_Investigate_Exact_Conflicts")
    .master("local[2]")
    .config("spark.driver.memory", "2g")
    .config("spark.sql.shuffle.partitions", "2")
    .config("spark.sql.adaptive.enabled", "true")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

df = spark.read.parquet(
    "data/processed/typed_cleaned_parquet"
)

feature_columns = [
    c for c in df.columns
    if c not in ["source_file", "Label"]
]

hashed = df.withColumn(
    "_feature_hash",
    F.xxhash64(*[F.col(c) for c in feature_columns])
)

candidate_keys = (
    hashed.groupBy("_feature_hash")
    .agg(F.countDistinct("Label").alias("label_count"))
    .filter(F.col("label_count") > 1)
    .select("_feature_hash")
)

candidates = hashed.join(
    candidate_keys,
    on="_feature_hash",
    how="inner"
)

exact_conflicts = (
    candidates.groupBy(*feature_columns)
    .agg(
        F.countDistinct("Label").alias("distinct_labels")
    )
    .filter(F.col("distinct_labels") > 1)
    .select(*feature_columns)
)

# Retrieve all original records belonging to exact conflicts.
conflict_records = df.join(
    exact_conflicts,
    on=feature_columns,
    how="inner"
)

print("\nCONFLICTING LABEL COMBINATIONS")
(
    conflict_records
    .groupBy("Label")
    .count()
    .orderBy(F.desc("count"))
    .show(30, truncate=False)
)

print("\nSOURCE FILE AND LABEL DISTRIBUTION")
(
    conflict_records
    .groupBy("source_file", "Label")
    .count()
    .orderBy("source_file", F.desc("count"))
    .show(100, truncate=False)
)

# Save the detailed records for further investigation.
conflict_records.write.mode("overwrite").parquet(
    "data/processed/exact_conflict_records"
)

print("\nDetailed records saved successfully.")

spark.stop()
