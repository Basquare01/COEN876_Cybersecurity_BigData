
import csv
import glob
import os
from collections import Counter

files = sorted(glob.glob("data/raw/*.csv"))

IDENTIFIER_COLUMNS = {
    "Flow ID",
    "Src IP",
    "Src Port",
    "Dst IP"
}

reference = None
results = []

print("\n========== FULL DATASET INTEGRITY AUDIT ==========\n")

for filepath in files:

    filename = os.path.basename(filepath)

    print(f"\nAuditing: {filename}")

    with open(filepath, "r", encoding="utf-8-sig",
              errors="replace", newline="") as f:

        reader = csv.reader(f)

        header = next(reader)
        expected_width = len(header)

        normalized_header = [
            col for col in header
            if col.strip() not in IDENTIFIER_COLUMNS
        ]

        if reference is None:
            reference = normalized_header

        schema_match = normalized_header == reference

        row_count = 0
        malformed = 0
        label_counts = Counter()

        for row in reader:
            row_count += 1

            if len(row) != expected_width:
                malformed += 1

            if len(row) == expected_width:
                label_counts[row[-1].strip()] += 1

            if row_count % 1000000 == 0:
                print(f"  Processed {row_count:,} rows...")

    result = {
        "file": filename,
        "columns": expected_width,
        "normalized_schema_match": schema_match,
        "records": row_count,
        "malformed_rows": malformed,
        "labels": dict(label_counts)
    }

    results.append(result)

    print("Raw columns:", expected_width)
    print("Normalized schema match:", schema_match)
    print("Total records:", f"{row_count:,}")
    print("Malformed records:", f"{malformed:,}")
    print("Label distribution:", dict(label_counts))

print("\n========== FINAL AUDIT SUMMARY ==========\n")

for result in results:
    print(
        f"{result['file']}: "
        f"{result['records']:,} records | "
        f"{result['malformed_rows']:,} malformed | "
        f"Schema match: {result['normalized_schema_match']}"
    )

print("\n========== AUDIT COMPLETED ==========")
