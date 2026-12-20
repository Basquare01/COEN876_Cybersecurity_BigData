from pyspark.sql import SparkSession, functions as F

spark = (
    SparkSession.builder
    .appName("COEN876_Conflict_Free_Dataset")
    .master("local[2]")
    .config("spark.driver.memory", "2g")
    .config("spark.sql.shuffle.partitions", "2")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

source = spark.read.parquet(
    "data/processed/typed_cleaned_parquet"
)

conflicts = spark.read.parquet(
    "data/processed/exact_conflict_records"
)

feature_columns = [
    c for c in source.columns
    if c not in ["source_file", "Label"]
]

# Identify all conflicting feature combinations.
conflict_keys = conflicts.select(
    *feature_columns
).distinct()

# Exclude every record belonging to a conflicting feature combination.
s = source.alias("s")
k = conflict_keys.alias("k")

join_condition = None

for c in feature_columns:
    condition = F.col(f"s.`{c}`").eqNullSafe(
        F.col(f"k.`{c}`")
    )

    join_condition = (
        condition if join_condition is None
        else join_condition & condition
    )

clean = s.join(
    k,
    on=join_condition,
    how="left_anti"
)

print("\n========== CONFLICT-FREE DATASET ==========")
print("Original records:", f"{source.count():,}")
print("Excluded records:", f"{conflicts.count():,}")
print("Remaining records:", f"{clean.count():,}")

print("\n========== REVISED CLASS DISTRIBUTION ==========")

clean.groupBy("Label").count().orderBy(
    F.desc("count")
).show(30, truncate=False)

output = "data/processed/conflict_free_v2_parquet"

clean.write.mode("errorifexists").parquet(output)

print("\nDataset saved to:", output)

spark.stop()
