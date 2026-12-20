from pyspark.sql import SparkSession, functions as F

spark = (
    SparkSession.builder
    .appName("Verify_Conflict_Exclusion")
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

features = [
    c for c in source.columns
    if c not in ["source_file", "Label"]
]

print("Source records:", source.count())
print("Saved conflict records:", conflicts.count())
print("Distinct conflict feature groups:",
      conflicts.select(*features).distinct().count())

print("\nConflict records by label:")
conflicts.groupBy("Label").count().show()

print("\nConflict records by source:")
conflicts.groupBy("source_file").count().show(
    20, truncate=False
)

spark.stop()
