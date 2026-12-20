
import csv
import glob
import os

files = sorted(glob.glob("data/raw/*.csv"))

print("\n========== CSV STRUCTURE AUDIT ==========\n")

for filepath in files:
    filename = os.path.basename(filepath)

    print(f"\nFILE: {filename}")

    try:
        with open(
            filepath,
            "r",
            encoding="utf-8-sig",
            errors="replace",
            newline=""
        ) as f:

            reader = csv.reader(f)
            header = next(reader)

            print("Header columns:", len(header))
            print("Last 5 headers:", header[-5:])

            for i, row in enumerate(reader):
                if i >= 5:
                    break

                print(f"Sample row {i + 1}: {len(row)} fields")

                if len(row) != len(header):
                    print("WARNING: FIELD COUNT MISMATCH")

    except Exception as e:
        print("ERROR:", str(e))

print("\n========== AUDIT COMPLETED ==========")
