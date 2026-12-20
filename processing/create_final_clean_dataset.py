from pyspark.sql import SparkSession, functions as F

spark = (
    SparkSession.builder
    .appName("COEN876_Final_Clean_Dataset")
    .master("local[2]")
    .config("spark.driver.memory", "2g")
    .config("spark.sql.shuffle.partitions", "2")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

SOURCE = "data/processed/typed_cleaned_parquet"
CONFLICTS = "data/processed/exact_conflict_records_v3"
OUTPUT = "data/processed/final_clean_parquet"

EXPECTED_TOTAL = 16_232_943
EXPECTED_EXCLUDED = 13_214
EXPECTED_REMAINING = EXPECTED_TOTAL - EXPECTED_EXCLUDED

df = spark.read.parquet(SOURCE)
conflicts = spark.read.parquet(CONFLICTS)

feature_columns = [
    c for c in df.columns
    if c not in ["Label", "source_file"]
]

left = df.alias("d")
right = conflicts.select(*feature_columns).distinct().alias("c")

condition = F.lit(True)

for c in feature_columns:
    condition = condition & F.col(f"d.`{c}`").eqNullSafe(
        F.col(f"c.`{c}`")
    )

clean = left.join(right, condition, "left_anti")

remaining = clean.count()

print("\n========== FINAL DATASET VALIDATION ==========")
print("Original records:", f"{EXPECTED_TOTAL:,}")
print("Conflicting records excluded:", f"{EXPECTED_EXCLUDED:,}")
print("Remaining records:", f"{remaining:,}")

if remaining != EXPECTED_REMAINING:
    raise ValueError(
        f"Expected {EXPECTED_REMAINING:,} records, got {remaining:,}"
    )

clean.write.mode("overwrite").parquet(OUTPUT)

print("\nFINAL CLEAN DATASET SAVED SUCCESSFULLY")
print("Output:", OUTPUT)

spark.stop()
