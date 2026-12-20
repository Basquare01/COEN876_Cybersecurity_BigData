
import os
import json
import csv
from pathlib import Path

from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import NumericType
from pyspark.storagelevel import StorageLevel

from pyspark.ml import Pipeline
from pyspark.ml.feature import (
    StringIndexer, Imputer, VectorAssembler
)
from pyspark.ml.classification import (
    DecisionTreeClassifier,
    RandomForestClassifier,
    LogisticRegression
)

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

INPUT = "data/processed/final_clean_parquet"
MODEL_DIR = Path("models")
REPORT_DIR = Path("reports")

TRAIN_CAP = 30000
TEST_CAP = 5000
SEED = 42

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

spark = (
    SparkSession.builder
    .appName("COEN876_Multiclass_Model_Training")
    .master("local[2]")
    .config("spark.driver.memory", "2g")
    .config("spark.executor.memory", "2g")
    .config("spark.sql.shuffle.partitions", "4")
    .config("spark.default.parallelism", "2")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

# --------------------------------------------------
# LOAD AND SPLIT DATA
# --------------------------------------------------

print("\n========== LOADING FINAL DATASET ==========")

df = spark.read.parquet(INPUT)

# Exclude provenance and timestamp from predictors.
numeric_cols = [
    field.name for field in df.schema.fields
    if isinstance(field.dataType, NumericType)
    and field.name not in ["Label"]
]

print("Numeric predictors:", len(numeric_cols))

train_raw, test_raw = df.randomSplit(
    [0.8, 0.2], seed=SEED
)

train_counts = {
    r["Label"]: r["count"]
    for r in train_raw.groupBy("Label").count().collect()
}

test_counts = {
    r["Label"]: r["count"]
    for r in test_raw.groupBy("Label").count().collect()
}

if len(train_counts) != 15 or len(test_counts) != 15:
    raise RuntimeError(
        "A class is missing from the train or test split. "
        "Do not proceed with incomplete class coverage."
    )

train_fractions = {
    label: min(1.0, TRAIN_CAP / count)
    for label, count in train_counts.items()
}

test_fractions = {
    label: min(1.0, TEST_CAP / count)
    for label, count in test_counts.items()
}

train = train_raw.sampleBy(
    "Label", train_fractions, seed=SEED
).persist(StorageLevel.MEMORY_AND_DISK)

test = test_raw.sampleBy(
    "Label", test_fractions, seed=SEED
).persist(StorageLevel.MEMORY_AND_DISK)

train_count = train.count()
test_count = test.count()

print("Training sample:", f"{train_count:,}")
print("Testing sample:", f"{test_count:,}")
print("Classes:", len(train_counts))

# --------------------------------------------------
# PREPROCESSING PIPELINE
# --------------------------------------------------

print("\n========== FEATURE PREPARATION ==========")

label_indexer = StringIndexer(
    inputCol="Label",
    outputCol="label_idx",
    handleInvalid="error"
)

protocol_indexer = StringIndexer(
    inputCol="Protocol",
    outputCol="protocol_idx",
    handleInvalid="keep"
)

imputed_cols = [
    f"imputed_{c}" for c in numeric_cols
]

imputer = Imputer(
    strategy="mean",
    inputCols=numeric_cols,
    outputCols=imputed_cols
)

assembler = VectorAssembler(
    inputCols=imputed_cols + ["protocol_idx"],
    outputCol="features",
    handleInvalid="error"
)

preprocessor = Pipeline(stages=[
    label_indexer,
    protocol_indexer,
    imputer,
    assembler
])

preprocessor_model = preprocessor.fit(train)

train_ready = preprocessor_model.transform(
    train
).select("label_idx", "features").persist(
    StorageLevel.MEMORY_AND_DISK
)

test_ready = preprocessor_model.transform(
    test
).select("label_idx", "features").persist(
    StorageLevel.MEMORY_AND_DISK
)

train_ready.count()
test_ready.count()

class_names = preprocessor_model.stages[0].labels

print("Prepared training and testing features.")
print("Number of classes:", len(class_names))

# --------------------------------------------------
# MODEL DEFINITIONS
# --------------------------------------------------

models = [
    (
        "Decision Tree",
        DecisionTreeClassifier(
            labelCol="label_idx",
            featuresCol="features",
            maxDepth=12,
            maxBins=32,
            seed=SEED
        )
    ),
    (
        "Random Forest",
        RandomForestClassifier(
            labelCol="label_idx",
            featuresCol="features",
            numTrees=15,
            maxDepth=10,
            maxBins=32,
            featureSubsetStrategy="sqrt",
            seed=SEED
        )
    ),
    (
        "Logistic Regression",
        LogisticRegression(
            labelCol="label_idx",
            featuresCol="features",
            maxIter=20,
            regParam=0.05,
            elasticNetParam=0.0
        )
    )
]

# --------------------------------------------------
# TRAIN AND EVALUATE
# --------------------------------------------------

comparison = []
all_class_metrics = {}

for model_name, classifier in models:

    print(f"\n========== TRAINING: {model_name} ==========")

    fitted = classifier.fit(train_ready)

    predictions = fitted.transform(test_ready).select(
        "label_idx", "prediction"
    )

    # Aggregate confusion matrix counts.
    rows = predictions.groupBy(
        "label_idx", "prediction"
    ).count().collect()

    matrix = {
        (int(r["label_idx"]), int(r["prediction"])): r["count"]
        for r in rows
    }

    total = sum(matrix.values())
    correct = sum(
        count for (actual, predicted), count in matrix.items()
        if actual == predicted
    )

    accuracy = correct / total if total else 0.0

    per_class = []

    for i, class_name in enumerate(class_names):

        tp = matrix.get((i, i), 0)

        fp = sum(
            count for (actual, predicted), count in matrix.items()
            if predicted == i and actual != i
        )

        fn = sum(
            count for (actual, predicted), count in matrix.items()
            if actual == i and predicted != i
        )

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

        per_class.append({
            "class": class_name,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "support": tp + fn
        })

    macro_precision = sum(
        x["precision"] for x in per_class
    ) / len(per_class)

    macro_recall = sum(
        x["recall"] for x in per_class
    ) / len(per_class)

    macro_f1 = sum(
        x["f1_score"] for x in per_class
    ) / len(per_class)

    result = {
        "model": model_name,
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "training_records": train_count,
        "testing_records": test_count
    }

    comparison.append(result)
    all_class_metrics[model_name] = per_class

    model_path = MODEL_DIR / model_name.lower().replace(" ", "_")
    fitted.write().overwrite().save(str(model_path))

    if model_name == "Random Forest":
        with open(
            REPORT_DIR / "confusion_matrix_random_forest.csv",
            "w", newline=""
        ) as f:
            writer = csv.writer(f)
            writer.writerow(
                ["Actual / Predicted"] + class_names
            )

            for i, class_name in enumerate(class_names):
                writer.writerow(
                    [class_name] + [
                        matrix.get((i, j), 0)
                        for j in range(len(class_names))
                    ]
                )

    print("Accuracy:", round(accuracy, 4))
    print("Macro Precision:", round(macro_precision, 4))
    print("Macro Recall:", round(macro_recall, 4))
    print("Macro F1:", round(macro_f1, 4))
    print("Model saved:", model_path)

# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

comparison.sort(
    key=lambda x: x["macro_f1"],
    reverse=True
)

with open(
    REPORT_DIR / "model_comparison.json", "w"
) as f:
    json.dump(comparison, f, indent=4)

with open(
    REPORT_DIR / "per_class_metrics.json", "w"
) as f:
    json.dump(all_class_metrics, f, indent=4)

print("\n========== FINAL MODEL COMPARISON ==========")

for result in comparison:
    print(
        result["model"],
        "| Accuracy:", round(result["accuracy"], 4),
        "| Macro F1:", round(result["macro_f1"], 4)
    )

print("\nBest model:", comparison[0]["model"])
print("\nAll model results saved in reports/")
print("Training pipeline completed successfully.")

train.unpersist()
test.unpersist()
train_ready.unpersist()
test_ready.unpersist()

spark.stop()
