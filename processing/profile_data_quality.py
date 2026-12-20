
from pathlib import Path
import json

from pyspark.sql import SparkSession, functions as F

# =====================================================
# 1. CONFIGURATION
# =====================================================

INPUT_PATH = "data/processed/normalized_parquet"
REPORT_DIR = Path("reports")

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# =====================================================
# 2. SPARK INITIALIZATION
# =====================================================

spark = (
    SparkSession.builder
    .appName("COEN876_Data_Quality_Audit")
    .master("local[2]")
    .config("spark.driver.memory", "2g")
    .config("spark.executor.memory", "2g")
    .config("spark.sql.shuffle.partitions", "2")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

# =====================================================
# 3. LOAD DATASET
# =====================================================

df = spark.read.parquet(INPUT_PATH)

total_records = df.count()

excluded_columns = {
    "Protocol",
    "Timestamp",
    "Label",
    "source_file"
}

numeric_columns = [
    c for c in df.columns
    if c not in excluded_columns
]

print("\n========== DATA QUALITY AUDIT ==========")
print(f"Total records: {total_records:,}")
print(f"Total columns: {len(df.columns)}")
print(f"Numeric candidate columns: {len(numeric_columns)}")

# =====================================================
# 4. BUILD QUALITY METRICS
# =====================================================

expressions = []

for column in numeric_columns:

    original = F.col(column)
    cleaned = F.trim(original)
    converted = cleaned.cast("double")

    expressions.extend([
        F.sum(
            F.when(original.isNull(), 1).otherwise(0)
        ).alias(f"{column}__null"),

        F.sum(
            F.when(
                original.isNotNull() & (cleaned == ""),
                1
            ).otherwise(0)
        ).alias(f"{column}__blank"),

        F.sum(
            F.when(
                F.isnan(converted),
                1
            ).otherwise(0)
        ).alias(f"{column}__nan"),

        F.sum(
            F.when(
                converted.isin(float("inf"), float("-inf")),
                1
            ).otherwise(0)
        ).alias(f"{column}__infinity"),

        F.sum(
            F.when(
                original.isNotNull()
                & (cleaned != "")
                & converted.isNull(),
                1
            ).otherwise(0)
        ).alias(f"{column}__non_numeric")
    ])

metrics = df.agg(*expressions).first().asDict()

# =====================================================
# 5. BUILD REPORT
# =====================================================

results = []

for column in numeric_columns:

    results.append({
        "column": column,
        "null_values": int(metrics.get(f"{column}__null") or 0),
        "blank_values": int(metrics.get(f"{column}__blank") or 0),
        "nan_values": int(metrics.get(f"{column}__nan") or 0),
        "infinite_values": int(metrics.get(f"{column}__infinity") or 0),
        "non_numeric_values": int(metrics.get(f"{column}__non_numeric") or 0)
    })

report_path = REPORT_DIR / "data_quality_report.json"

with open(report_path, "w") as f:
    json.dump({
        "total_records": total_records,
        "total_columns": len(df.columns),
        "numeric_candidate_columns": len(numeric_columns),
        "column_quality": results
    }, f, indent=4)

# =====================================================
# 6. DISPLAY SUMMARY
# =====================================================

print("\n========== QUALITY SUMMARY ==========")

for key in [
    "null_values",
    "blank_values",
    "nan_values",
    "infinite_values",
    "non_numeric_values"
]:
    total = sum(item[key] for item in results)
    print(f"{key}: {total:,}")

print("\n========== COLUMNS REQUIRING ATTENTION ==========")

problem_columns = [
    item for item in results
    if any(item[key] > 0 for key in [
        "null_values",
        "blank_values",
        "nan_values",
        "infinite_values",
        "non_numeric_values"
    ])
]

if problem_columns:
    for item in problem_columns:
        print(
            f"{item['column']}: "
            f"null={item['null_values']:,}, "
            f"blank={item['blank_values']:,}, "
            f"NaN={item['nan_values']:,}, "
            f"infinity={item['infinite_values']:,}, "
            f"non-numeric={item['non_numeric_values']:,}"
        )
else:
    print("No numeric-column quality issues detected.")

print(f"\nFull report saved to: {report_path}")

spark.stop()
