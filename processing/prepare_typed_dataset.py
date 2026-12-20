
from pathlib import Path

from pyspark.sql import SparkSession, functions as F

INPUT_PATH = "data/processed/normalized_parquet"
OUTPUT_PATH = Path("data/processed/typed_cleaned_parquet")

spark = (
    SparkSession.builder
    .appName("COEN876_Typed_Dataset_Preparation")
    .master("local[2]")
    .config("spark.driver.memory", "2g")
    .config("spark.executor.memory", "2g")
    .config("spark.sql.shuffle.partitions", "2")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

if OUTPUT_PATH.exists():
    raise FileExistsError(
        f"{OUTPUT_PATH} already exists. "
        "Inspect it before deciding whether to overwrite."
    )

df = spark.read.parquet(INPUT_PATH)

print("Loaded records:", f"{df.count():,}")

# Exclude identifiers, categorical fields and metadata
non_numeric = {
    "Protocol",
    "Timestamp",
    "Label",
    "source_file"
}

numeric_columns = [
    c for c in df.columns if c not in non_numeric
]

# Convert numerical feature columns to double
for column in numeric_columns:
    df = df.withColumn(
        column,
        F.trim(F.col(column)).cast("double")
    )

# Identify records whose two flow-rate features are undefined
bytes_rate = F.col("Flow Byts/s")
packets_rate = F.col("Flow Pkts/s")

invalid_rate = (
    bytes_rate.isNull()
    | F.isnan(bytes_rate)
    | (bytes_rate == float("inf"))
    | (bytes_rate == float("-inf"))
    | packets_rate.isNull()
    | F.isnan(packets_rate)
    | (packets_rate == float("inf"))
    | (packets_rate == float("-inf"))
)

df = df.withColumn(
    "zero_duration_rate_invalid",
    F.when(invalid_rate, 1).otherwise(0)
)

# Replace non-finite rate values with null
for column in ["Flow Byts/s", "Flow Pkts/s"]:
    value = F.col(column)

    df = df.withColumn(
        column,
        F.when(
            value.isNull()
            | F.isnan(value)
            | (value == float("inf"))
            | (value == float("-inf")),
            None
        ).otherwise(value)
    )

# Preserve Protocol and Timestamp as strings for now.
# Their encoding and temporal treatment will be handled separately.

print("\nWriting typed dataset...", flush=True)

df.write \
    .mode("errorifexists") \
    .option("compression", "snappy") \
    .parquet(str(OUTPUT_PATH))

# Read-back verification
result = spark.read.parquet(str(OUTPUT_PATH))

records = result.count()
invalid_indicators = result.filter(
    F.col("zero_duration_rate_invalid") == 1
).count()

remaining_invalid = result.filter(
    F.isnan("Flow Byts/s")
    | F.isnan("Flow Pkts/s")
    | (F.col("Flow Byts/s") == float("inf"))
    | (F.col("Flow Byts/s") == float("-inf"))
    | (F.col("Flow Pkts/s") == float("inf"))
    | (F.col("Flow Pkts/s") == float("-inf"))
).count()

print("\n========== PREPARATION RESULTS ==========")
print("Records:", f"{records:,}")
print("Columns:", len(result.columns))
print("Zero-duration indicators:", f"{invalid_indicators:,}")
print("Remaining non-finite rate values:", remaining_invalid)
print("Output:", OUTPUT_PATH)

if records != 16_232_943:
    raise RuntimeError("Record count verification failed.")

if invalid_indicators != 95_760:
    raise RuntimeError("Invalid-rate indicator count mismatch.")

if remaining_invalid != 0:
    raise RuntimeError("Non-finite rate values remain.")

spark.stop()
