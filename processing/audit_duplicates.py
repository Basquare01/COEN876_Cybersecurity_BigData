
from pyspark.sql import SparkSession, functions as F

spark = (
    SparkSession.builder
    .appName("COEN876_Duplicate_Audit")
    .master("local[2]")
    .config("spark.driver.memory", "2g")
    .config("spark.sql.shuffle.partitions", "2")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

INPUT = "data/processed/typed_cleaned_parquet"

df = spark.read.parquet(INPUT)

# Exclude source_file: identical flows from different source
# files should also be detected.
feature_columns = [
    c for c in df.columns if c != "source_file"
]

print("Total records:", f"{df.count():,}")
print("Columns used for comparison:", len(feature_columns))

# Hash the complete feature-and-label record.
hashed = df.withColumn(
    "_record_hash",
    F.xxhash64(*[F.col(c) for c in feature_columns])
)

# Count occurrences of each record hash.
hash_counts = (
    hashed.groupBy("_record_hash")
    .count()
)

duplicate_groups = hash_counts.filter(F.col("count") > 1)

print("\n========== DUPLICATE SUMMARY ==========")

groups = duplicate_groups.count()

duplicate_records = (
    duplicate_groups
    .agg(F.sum("count").alias("n"))
    .first()["n"]
)

excess_records = duplicate_records - groups if groups else 0

print("Duplicate groups:", f"{groups:,}")
print("Records in duplicate groups:", f"{duplicate_records or 0:,}")
print("Excess duplicate occurrences:", f"{excess_records or 0:,}")

# Investigate whether matching feature hashes have
# different labels. Verify using full feature equality.
feature_only = [
    c for c in feature_columns if c != "Label"
]

feature_hashes = df.withColumn(
    "_feature_hash",
    F.xxhash64(*[F.col(c) for c in feature_only])
)

conflicts = (
    feature_hashes
    .groupBy("_feature_hash")
    .agg(F.countDistinct("Label").alias("label_count"))
    .filter(F.col("label_count") > 1)
)

print(
    "Feature-hash groups with conflicting labels:",
    f"{conflicts.count():,}"
)

print("\nNote: Hash matches are candidate groups.")
print("Full-column equality verification is required before")
print("classifying any candidate as an exact duplicate.")

spark.stop()
