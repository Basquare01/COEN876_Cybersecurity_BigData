
import csv
import glob
import os

files = sorted(glob.glob("data/raw/*.csv"))

print("\n========== HEADER ARTIFACT INVESTIGATION ==========\n")

total_suspicious = 0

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
        header = next(reader)

        suspicious = []

        for line_number, row in enumerate(reader, start=2):

            if row and row[-1].strip() == "Label":

                suspicious.append({
                    "line": line_number,
                    "row": row,
                    "matches_header": (
                        [x.strip() for x in row] ==
                        [x.strip() for x in header]
                    )
                })

    if suspicious:

        print(f"\nFILE: {filename}")
        print("Suspicious records:", len(suspicious))

        for item in suspicious[:3]:

            print("\nLine:", item["line"])
            print("Matches complete header:", item["matches_header"])
            print("First 10 fields:", item["row"][:10])
            print("Last 5 fields:", item["row"][-5:])

        total_suspicious += len(suspicious)

print("\n========== INVESTIGATION SUMMARY ==========")
print("Total suspicious records:", total_suspicious)
print("\nInvestigation completed.")
