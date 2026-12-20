
import csv
import glob
import os
from collections import Counter

files = sorted(glob.glob("data/raw/*.csv"))

headers = {}

print("\n========== CSV HEADER COMPARISON ==========\n")

for filepath in files:
    filename = os.path.basename(filepath)

    with open(
        filepath,
        "r",
        encoding="utf-8-sig",
        errors="replace",
        newline=""
    ) as f:
        reader = csv.reader(f)
        header = [name.strip() for name in next(reader)]

    headers[filename] = header

    duplicates = [
        name for name, count in Counter(header).items()
        if count > 1
    ]

    label_positions = [
        i for i, name in enumerate(header)
        if name.lower() == "label"
    ]

    print(f"\nFILE: {filename}")
    print("Column count:", len(header))
    print("Label position (zero-based):", label_positions)
    print("Duplicate headers:", duplicates or "None")

reference_name = next(iter(headers))
reference = headers[reference_name]

print("\n========== REFERENCE SCHEMA ==========")
print("Reference:", reference_name)
print("Reference columns:", len(reference))

for filename, header in headers.items():
    print(f"\n--- Comparing: {filename} ---")

    if header == reference:
        print("EXACT MATCH")
        continue

    ref_set = set(reference)
    current_set = set(header)

    print("Additional columns:", current_set - ref_set)
    print("Missing columns:", ref_set - current_set)

    print("\nPositional differences:")

    for i, (a, b) in enumerate(zip(reference, header)):
        if a != b:
            print(f"Position {i}: reference={a!r}, current={b!r}")

    if len(reference) != len(header):
        print(
            "Different lengths:",
            len(reference),
            "versus",
            len(header)
        )

print("\n========== COMPLETE HEADER OF 84-COLUMN FILE ==========")

for filename, header in headers.items():
    if len(header) != 80:
        print("\nFILE:", filename)

        for i, column in enumerate(header):
            print(f"{i:02d}: {column}")

print("\n========== COMPARISON COMPLETED ==========")
