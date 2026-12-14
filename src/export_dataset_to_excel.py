"""
export_dataset_to_excel.py
Digital Payment Fraud Detection | Author: Sharmistha Mazumdar

PURPOSE
    Converts the COMPLETE original Kaggle dataset (data/paysim.csv, 6,362,620 rows)
    into Excel format for submission.

WHY SEVERAL FILES?
    One Excel sheet holds at most 1,048,576 rows. The dataset has 6.36 million,
    so it is split into parts of 1,000,000 rows each (7 files). Every part has
    the same 11 original columns and the header row; nothing is changed or removed.

HOW TO RUN (from the project folder, venv active):
    pip install xlsxwriter        # once
    python src/export_dataset_to_excel.py

OUTPUT
    data/excel_full/paysim_part1_of_7.xlsx ... paysim_part7_of_7.xlsx
"""

import csv
import math
import time
from pathlib import Path

import xlsxwriter

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "paysim.csv"
OUT_DIR = ROOT / "data" / "excel_full"
ROWS_PER_FILE = 1_000_000          # safely below Excel's 1,048,576-row limit


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Count rows quickly without loading the whole file
    with open(RAW_CSV, "rb") as f:
        total_rows = sum(1 for _ in f) - 1          # minus the header
    n_parts = math.ceil(total_rows / ROWS_PER_FILE)
    print(f"Original dataset: {total_rows:,} rows -> {n_parts} Excel file(s) "
          f"of up to {ROWS_PER_FILE:,} rows")

    written = 0
    start = time.time()
    with open(RAW_CSV, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        for part in range(1, n_parts + 1):
            out = OUT_DIR / f"paysim_part{part}_of_{n_parts}.xlsx"
            # constant_memory streams each row to disk: low RAM even for 1M rows
            wb = xlsxwriter.Workbook(out, {"constant_memory": True})
            ws = wb.add_worksheet("paysim")
            ws.write_row(0, 0, header)
            first = written + 1
            r = 0
            for row in reader:
                r += 1
                # keep the original types: step/isFraud/isFlaggedFraud as integers,
                # money columns as decimals, IDs and type as text
                ws.write_row(r, 0, [int(row[0]), row[1], float(row[2]), row[3],
                                    float(row[4]), float(row[5]), row[6],
                                    float(row[7]), float(row[8]),
                                    int(row[9]), int(row[10])])
                if r == ROWS_PER_FILE:
                    break
            ws.freeze_panes(1, 0)          # keep the header visible when scrolling
            wb.close()
            written += r
            print(f"  Part {part}/{n_parts}: rows {first:,}-{written:,} -> {out.name} "
                  f"({out.stat().st_size / 1e6:.0f} MB, {time.time() - start:.0f}s elapsed)")

    if written != total_rows:
        raise RuntimeError(f"Row count mismatch: wrote {written:,} of {total_rows:,}")
    print(f"Done. All {written:,} rows exported to {OUT_DIR.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
