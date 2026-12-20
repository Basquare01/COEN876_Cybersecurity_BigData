
from pyspark.sql import SparkSession, functions as F

spark = (
    SparkSession.builder
    .appName("COEN876_NonFinite_Investigation")
    .master("local[2]")
    .config("spark.driver.memory", "2g")
    .config("spark.sql.shuffle.partitions", "2")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

df = spark.read.parquet("data/processed/normalized_parquet")

for feature in ["Flow Byts/s", "Flow Pkts/s"]:

    x = F.col(feature).cast("double")

    df = df.withColumn(
        f"{feature}_invalid",
        F.when(
            x.isNull() | F.isnan(x) |
            (x == float("inf")) |
            (x == float("-inf")),
            1
        ).otherwise(0)
    )

    print(f"\n========== {feature}: BY ATTACK CLASS ==========")

    df.groupBy("Label").agg(
        F.count("*").alias("total_records"),
        F.sum(f"{feature}_invalid").alias("invalid_records")
    ).withColumn(
        "invalid_percentage",
        F.round(
            F.col("invalid_records") * 100 /
            F.col("total_records"), 4
        )
    ).orderBy(
        F.col("invalid_records").desc()
    ).show(20, False)

print("\n========== INVALID VALUES BY SOURCE FILE ==========")

df.groupBy("source_file").agg(
    F.sum("Flow Byts/s_invalid").alias("invalid_flow_bytes"),
    F.sum("Flow Pkts/s_invalid").alias("invalid_flow_packets")
).orderBy("source_file").show(20, False)

spark.stop()
