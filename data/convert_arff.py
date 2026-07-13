"""Convert the UCI ARFF dataset to CSV format."""
import csv
from pathlib import Path

import pandas as pd

arff_path = Path(__file__).parent / "Training Dataset.arff"
csv_path = Path(__file__).parent / "phishing_dataset.csv"

# Parse ARFF
lines = arff_path.read_text().strip().splitlines()
data_start = None
col_names = []

for i, line in enumerate(lines):
    stripped = line.strip()
    if stripped.lower().startswith("@attribute"):
        parts = stripped.split()
        col_names.append(parts[1])
    if stripped.lower() == "@data":
        data_start = i + 1
        break

print(f"Columns found: {len(col_names)}")
print(f"First 5: {col_names[:5]}")
print(f"Last 3: {col_names[-3:]}")

# Write CSV
rows_written = 0
with open(csv_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(col_names)
    for line in lines[data_start:]:
        stripped = line.strip()
        if stripped and not stripped.startswith("@"):
            writer.writerow(stripped.split(","))
            rows_written += 1

print(f"\nConverted {rows_written} instances -> {csv_path}")

# Verify
df = pd.read_csv(csv_path)
print(f"CSV shape: {df.shape}")
print(f"Label distribution:\n{df['Result'].value_counts()}")
