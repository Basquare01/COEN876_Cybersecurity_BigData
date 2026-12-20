
import os
import glob
import json
from pathlib import Path

from pyspark.sql import SparkSession, functions as F

# =====================================================
# 1. CONFIGURATION
# =====================================================

INPUT_PATH = "data/raw/*.csv"
STAGING_PATH = Path("data/processed/normalization_staging")
FINAL_PATH = Path("data/processed/normalized_parquet")
MANIFEST_PATH = STAGING_PATH / "manifest.json"

IDENTIFIER_COLUMNS = [
    "Flow ID",
    "Src IP",
    "Src Port",
    "Dst IP"
]

EXPECTED_VALID_ROWS = 16_232_943

# =====================================================
# 2. SPARK INITIALIZATION
# =====================================================

spark = (
    SparkSession.builder
    .appName("COEN876_Safe_Normalization")
    .master("local[2]")
    .config("spark.driver.memory", "2g")
    .config("spark.executor.memory", "2g")
    .config("spark.sql.shuffle.partitions", "2")
    .config("spark.sql.files.maxPartitionBytes", "64m")
    .config("spark.driver.maxResultSize", "512m")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

# =====================================================
# 3. INPUT AND DIRECTORY SETUP
# =====================================================

files = sorted(glob.glob(INPUT_PATH))

if len(files) != 10:
    raise RuntimeError(
        f"Expected 10 CSV files, found {len(files)}"
    )

STAGING_PATH.mkdir(parents=True, exist_ok=True)

# Reference schema
reference_df = (
    spark.read
    .option("header", "true")
    .option("inferSchema", "false")
    .csv(files[0])
)

expected_columns = reference_df.columns

# Load existing manifest for recovery
if MANIFEST_PATH.exists():
    with open(MANIFEST_PATH, "r") as f:
        manifest = json.load(f)
else:
    manifest = {}

print("\n========== NORMALIZATION STARTED ==========")
print("Source files:", len(files))
print("Reference columns:", len(expected_columns))

# =====================================================
# 4. PROCESS EACH FILE
# =====================================================

for index, filepath in enumerate(files, start=1):

    filename = os.path.basename(filepath)
    safe_name = filename.replace(".csv", "")
    output_dir = STAGING_PATH / safe_name

    print(f"\n[{index}/10] Processing: {filename}", flush=True)

    # Skip previously verified outputs
    if filename in manifest and output_dir.exists():
        print("Previously verified. Skipping.", flush=True)
        continue

    # Remove incomplete output from a previous attempt
    if output_dir.exists():
        import shutil
        shutil.rmtree(output_dir)

    df = (
        spark.read
        .option("header", "true")
        .option("inferSchema", "false")
        .option("mode", "PERMISSIVE")
        .csv(filepath)
    )

    # Drop the four additional identifier columns
    columns_to_drop = [
        c for c in IDENTIFIER_COLUMNS if c in df.columns
    ]

    df = df.drop(*columns_to_drop)

    # Validate schema
    if set(df.columns) != set(expected_columns):
        raise RuntimeError(
            f"Schema mismatch: {filename}"
        )

    df = df.select(*expected_columns)

    # Remove repeated header rows
    df = df.filter(
        F.trim(F.col("Label")) != "Label"
    )

    # Add provenance information
    df = df.withColumn(
        "source_file",
        F.lit(filename)
    )

    # Count before writing
    row_count = df.count()

    print(
        f"Valid records: {row_count:,}",
        flush=True
    )

    # Write each source independently
    (
        df.write
        .mode("overwrite")
        .option("compression", "snappy")
        .parquet(str(output_dir))
    )

    # Read back and verify the written data
    check = spark.read.parquet(str(output_dir))

    written_count = check.count()

    if written_count != row_count:
        raise RuntimeError(
            f"Verification failed for {filename}: "
            f"expected {row_count}, got {written_count}"
        )

    if len(check.columns) != 81:
        raise RuntimeError(
            f"Incorrect column count for {filename}"
        )

    # Record successful processing
    manifest[filename] = {
        "records": written_count,
        "columns": len(check.columns),
        "status": "verified"
    }

    with open(MANIFEST_PATH, "w") as f:
        json.dump(manifest, f, indent=4)

    print(
        f"SUCCESS: {filename} verified.",
        flush=True
    )

    # Release references before next file
    del df, check

# =====================================================
# 5. VALIDATE ALL SOURCE FILES
# =====================================================

if len(manifest) != 10:
    raise RuntimeError(
        f"Only {len(manifest)} of 10 files verified."
    )

total_records = sum(
    item["records"] for item in manifest.values()
)

print("\n========== SOURCE VALIDATION ==========")
print("Verified files:", len(manifest))
print(f"Total valid records: {total_records:,}")

if total_records != EXPECTED_VALID_ROWS:
    raise RuntimeError(
        f"Record mismatch. Expected {EXPECTED_VALID_ROWS:,}, "
        f"got {total_records:,}"
    )

# =====================================================
# 6. BUILD FINAL PARQUET DATASET
# =====================================================

if FINAL_PATH.exists():
    raise RuntimeError(
        "Final output already exists. "
        "Do not overwrite it automatically."
    )

print("\nCombining verified Parquet datasets...", flush=True)

staged_paths = [
    str(STAGING_PATH / filename.replace(".csv", ""))
    for filename in sorted(manifest.keys())
]

combined = spark.read.parquet(*staged_paths)

final_count = combined.count()

if final_count != EXPECTED_VALID_ROWS:
    raise RuntimeError(
        f"Final verification failed: {final_count:,}"
    )

combined.write \
    .mode("errorifexists") \
    .option("compression", "snappy") \
    .parquet(str(FINAL_PATH))

# Final read-back verification
final_df = spark.read.parquet(str(FINAL_PATH))

verified_final_count = final_df.count()

if verified_final_count != EXPECTED_VALID_ROWS:
    raise RuntimeError(
        "Final Parquet read-back verification failed."
    )

print("\n========== NORMALIZATION COMPLETED ==========")
print("Files verified:", len(manifest))
print(f"Final records: {verified_final_count:,}")
print("Final columns:", len(final_df.columns))
print("Output:", FINAL_PATH)

spark.stop()

