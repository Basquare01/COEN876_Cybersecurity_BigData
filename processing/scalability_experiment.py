
import json
import time
from pathlib import Path
from statistics import median

import pandas as pd
import plotly.express as px

from pyspark.sql import SparkSession, functions as F

BASE = Path(__file__).resolve().parents[1]
SOURCE = BASE / "data/processed/final_clean_parquet"
BENCHMARK_DIR = BASE / "data/processed/scalability"
REPORT_DIR = BASE / "reports"

BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

spark = (
    SparkSession.builder
    .appName("COEN876_Improved_Scalability_Experiment")
    .master("local[2]")
    .config("spark.driver.memory", "2g")
    .config("spark.executor.memory", "2g")
    .config("spark.sql.shuffle.partitions", "4")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

def run_aggregation(df):
    return (
        df.groupBy("Label")
        .agg(
            F.count("*").alias("records"),
            F.avg("Flow Duration").alias("avg_flow_duration"),
            F.avg("Tot Fwd Pkts").alias("avg_forward_packets")
        )
        .collect()
    )

results = []

try:
    print("\n========== IMPROVED SCALABILITY EXPERIMENT ==========")

    source_df = spark.read.parquet(str(SOURCE))

    label_counts = {
        row["Label"]: row["count"]
        for row in source_df.groupBy("Label").count().collect()
    }

    datasets = {}

    # Prepare stratified physical datasets.
    for label, fraction in [("25%", 0.25), ("50%", 0.50)]:
        fractions = {name: fraction for name in label_counts}

        output = BENCHMARK_DIR / label.replace("%", "pct")

        print(f"\nPreparing stratified {label} dataset...")

        sampled = source_df.stat.sampleBy(
            "Label",
            fractions,
            seed=42
        )

        (
            sampled.write
            .mode("overwrite")
            .parquet(str(output))
        )

        datasets[label] = spark.read.parquet(str(output))

        actual = datasets[label].count()
        print(f"{label} records prepared: {actual:,}")

    # The 100% benchmark reads the complete original clean dataset.
    datasets["100%"] = source_df

    # Warm up each dataset before collecting measurements.
    print("\n========== WARM-UP RUNS ==========")

    for label, df in datasets.items():
        print(f"Warming up {label}...")
        run_aggregation(df)

    # Three trials, with different execution orders.
    trial_orders = [
        ["25%", "50%", "100%"],
        ["100%", "50%", "25%"],
        ["50%", "25%", "100%"]
    ]

    trial_times = {label: [] for label in datasets}
    record_counts = {}
    group_counts = {}

    print("\n========== MEASURED TRIALS ==========")

    for trial_number, order in enumerate(trial_orders, start=1):
        print(f"\nTrial {trial_number}")

        for label in order:
            df = datasets[label]

            start = time.perf_counter()
            summary = run_aggregation(df)
            elapsed = time.perf_counter() - start

            actual_records = sum(row["records"] for row in summary)

            trial_times[label].append(elapsed)
            record_counts[label] = actual_records
            group_counts[label] = len(summary)

            print(
                f"{label}: {elapsed:.3f}s | "
                f"{actual_records:,} records | "
                f"{len(summary)} classes"
            )

    # Calculate median execution time and throughput.
    for label in ["25%", "50%", "100%"]:
        median_time = median(trial_times[label])
        records = record_counts[label]

        results.append({
            "data_volume": label,
            "records": records,
            "median_execution_time_seconds": round(median_time, 3),
            "throughput_records_per_second": round(
                records / median_time, 2
            ),
            "aggregation_groups": group_counts[label],
            "trial_1_seconds": round(trial_times[label][0], 3),
            "trial_2_seconds": round(trial_times[label][1], 3),
            "trial_3_seconds": round(trial_times[label][2], 3)
        })

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        REPORT_DIR / "scalability_results.csv",
        index=False
    )

    with open(REPORT_DIR / "scalability_results.json", "w") as f:
        json.dump(results, f, indent=4)

    # Execution-time chart.
    fig = px.bar(
        results_df,
        x="data_volume",
        y="median_execution_time_seconds",
        text="median_execution_time_seconds",
        title="Spark Scalability: Median Execution Time",
        labels={
            "data_volume": "Dataset Volume",
            "median_execution_time_seconds": "Median Time (seconds)"
        }
    )

    fig.write_html(
        str(REPORT_DIR / "scalability_chart.html")
    )

    # Throughput chart.
    throughput_fig = px.bar(
        results_df,
        x="data_volume",
        y="throughput_records_per_second",
        text="throughput_records_per_second",
        title="Spark Processing Throughput",
        labels={
            "data_volume": "Dataset Volume",
            "throughput_records_per_second": "Records per Second"
        }
    )

    throughput_fig.write_html(
        str(REPORT_DIR / "scalability_throughput.html")
    )

    print("\n========== FINAL RESULTS ==========")
    print(results_df.to_string(index=False))

    print("\nReports saved in:", REPORT_DIR)
    print("IMPROVED SCALABILITY EXPERIMENT COMPLETED")

finally:
    spark.stop()
