
from pyspark.sql import SparkSession, functions as F

spark = (
    SparkSession.builder
    .appName("COEN876_Exact_Duplicate_Conflict_Verification")
    .master("local[2]")
    .config("spark.driver.memory", "2g")
    .config("spark.sql.shuffle.partitions", "2")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

df = spark.read.parquet(
    "data/processed/typed_cleaned_parquet"
)

# Exclude source_file so identical flows across source files
# can be compared.
feature_columns = [
    c for c in df.columns
    if c not in ["source_file", "Label"]
]

# Identify candidate conflicting feature hashes.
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

print(
    "Candidate hash groups:",
    f"{candidate_keys.count():,}",
    flush=True
)

# Retrieve candidate records.
candidates = hashed.join(
    candidate_keys,
    on="_feature_hash",
    how="inner"
).drop("_feature_hash")

# Verify using exact feature values.
exact_conflicts = (
    candidates.groupBy(*feature_columns)
    .agg(
        F.countDistinct("Label").alias("distinct_labels"),
        F.count("*").alias("record_count"),
        F.collect_set("Label").alias("labels")
    )
    .filter(F.col("distinct_labels") > 1)
)

conflict_groups = exact_conflicts.count()

expected_record_count = (
    exact_conflicts
    .agg(F.sum("record_count").alias("n"))
    .first()["n"] or 0
)

print("\n========== EXACT CONFLICT RESULTS ==========")
print("Exact conflicting feature groups:", f"{conflict_groups:,}")
print("Records in exact conflicting groups:", f"{expected_record_count:,}")

print("\n========== CONFLICTING LABEL COMBINATIONS ==========")

exact_conflicts.groupBy("labels").count().orderBy(
    F.col("count").desc()
).show(30, truncate=False)

# Save all original records belonging to exact conflicting groups.
# Use null-safe matching and retain the original Label and source_file.

h = hashed.alias("h")
e = exact_conflicts.select(*feature_columns).alias("e")

condition = F.lit(True)

for c in feature_columns:
    condition = condition & F.col(f"h.`{c}`").eqNullSafe(
        F.col(f"e.`{c}`")
    )

conflict_records = (
    h.join(e, condition, "inner")
    .select("h.*")
    .drop("_feature_hash")
)

# Validate before saving.
saved_record_count = conflict_records.count()
saved_group_count = (
    conflict_records
    .select(*feature_columns)
    .distinct()
    .count()
)

print("\n========== FINAL EXTRACTION VALIDATION ==========")
print("Records extracted:", f"{saved_record_count:,}")
print("Distinct feature groups:", f"{saved_group_count:,}")

if saved_record_count != expected_record_count or saved_group_count != conflict_groups:
    raise ValueError("Conflict extraction validation failed. Output not saved.")

conflict_records.write.mode("overwrite").parquet(
    "data/processed/exact_conflict_records_v3"
)

print("Verified conflict records saved successfully.")

spark.stop()
