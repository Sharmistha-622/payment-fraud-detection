"""
data_cleaning.py
Digital Payment Fraud Detection | Author: Sharmistha Mazumdar

PURPOSE
    Step 2 of the pipeline (Python). Takes the table cleaned in MySQL
    (data/paysim_clean.csv), re-validates it independently in pandas, shrinks
    its memory footprint, and saves a fast-loading Parquet file for EDA and ML.
    It also creates the Excel sample of the ORIGINAL dataset for submission.

    If the SQL step has not been run yet, the script applies the same cleaning
    rules in pandas itself, so the pipeline never blocks.

WHY DO THIS IN PYTHON AS WELL AS SQL?
    1. Cross-checking: two independent implementations that agree are strong
       evidence that the cleaning is correct.
    2. Parquet is a compressed, typed format: it loads ~10x faster than CSV,
       which matters when you reload 6.3 million rows many times.

HOW TO RUN (from the project folder, venv active):
    python src/data_cleaning.py

OUTPUTS
    data/paysim_clean.parquet               -> used by eda.py and train_model.py
    data/paysim_original_sample.xlsx        -> 100,000-row Excel sample of the raw data
    reports/data_quality_report.txt         -> what was checked and what was found
"""

from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths: everything is relative to the project folder, so the script works on
# any computer without editing.
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "paysim.csv"
CLEAN_CSV = ROOT / "data" / "paysim_clean.csv"          # produced by sql/01_load_and_clean.sql + src/export_from_mysql.py
CLEAN_PARQUET = ROOT / "data" / "paysim_clean.parquet"
EXCEL_SAMPLE = ROOT / "data" / "paysim_original_sample.xlsx"
REPORT = ROOT / "reports" / "data_quality_report.txt"

EXCEL_SAMPLE_ROWS = 100_000   # Excel's hard limit is 1,048,576 rows, so we sample
RANDOM_SEED = 42              # fixed seed = the same sample every time (reproducible)

VALID_TYPES = ["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"]

report_lines: list[str] = []


def log(message: str = "") -> None:
    """Print a line and also keep it for the written report."""
    print(message)
    report_lines.append(message)


# ---------------------------------------------------------------------------
# Fallback: the same cleaning rules as the SQL file, written in pandas
# ---------------------------------------------------------------------------
def clean_in_pandas(raw: pd.DataFrame) -> pd.DataFrame:
    """Re-implements sql/01_load_and_clean.sql rules R1-R8 in pandas."""
    df = raw.copy()
    df.insert(0, "transaction_id", np.arange(1, len(df) + 1))

    # R1 duplicates, R2 invalid values
    df = df.drop_duplicates(subset=[c for c in df.columns if c != "transaction_id"])
    df["type"] = df["type"].str.strip().str.upper()
    df = df[(df["amount"] >= 0) & df["step"].between(1, 744)
            & df["isFraud"].isin([0, 1]) & df["type"].isin(VALID_TYPES)]

    hour = (df["step"] - 1) % 24
    out = pd.DataFrame({
        "transaction_id": df["transaction_id"],
        "step": df["step"],
        "day_of_month": (df["step"] - 1) // 24 + 1,
        "hour_of_day": hour,
        "time_of_day": pd.cut(hour, bins=[-1, 5, 11, 17, 23],
                              labels=["Night (00-05)", "Morning (06-11)",
                                      "Afternoon (12-17)", "Evening (18-23)"]).astype(str),
        "transaction_type": df["type"],
        "amount": df["amount"],
        "amount_band": pd.cut(df["amount"], bins=[-0.01, 0, 9_999.999, 99_999.999, 999_999.999, np.inf],
                              labels=["0. Zero", "1. < 10K", "2. 10K - 100K",
                                      "3. 100K - 1M", "4. 1M+"]).astype(str),
        "sender_id": df["nameOrig"].str.strip(),
        "sender_balance_before": df["oldbalanceOrg"],
        "sender_balance_after": df["newbalanceOrig"],
        "receiver_id": df["nameDest"].str.strip(),
        "receiver_type": np.where(df["nameDest"].str.strip().str[0] == "M", "Merchant", "Customer"),
        "receiver_balance_before": df["oldbalanceDest"],
        "receiver_balance_after": df["newbalanceDest"],
        "sender_balance_error": (df["newbalanceOrig"] + df["amount"] - df["oldbalanceOrg"]).round(2),
        "receiver_balance_error": (df["oldbalanceDest"] + df["amount"] - df["newbalanceDest"]).round(2),
        "is_zero_amount": (df["amount"] == 0).astype(int),
        "sender_account_emptied": ((df["oldbalanceOrg"] > 0) & (df["newbalanceOrig"] == 0)).astype(int),
        "is_fraud": df["isFraud"],
        "is_flagged_fraud": df["isFlaggedFraud"],
    })
    return out


# ---------------------------------------------------------------------------
# Memory optimisation: smaller data types = less RAM and faster code
# ---------------------------------------------------------------------------
def optimise_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Downcast numbers and turn repeated text into 'category'."""
    for col in ["step", "day_of_month", "hour_of_day"]:
        df[col] = pd.to_numeric(df[col], downcast="integer")

    # 0/1 flags stay int32, NOT int8: we SUM them over millions of rows, and an
    # int8 sum overflows past 127 (a classic silent bug).
    for col in ["is_zero_amount", "sender_account_emptied", "is_fraud",
                "is_flagged_fraud", "transaction_id"]:
        df[col] = df[col].astype("int32")

    # A column with only 5 distinct values stored 6 million times is wasteful
    # as text; 'category' stores each value once plus a small integer code.
    for col in ["transaction_type", "time_of_day", "amount_band", "receiver_type"]:
        df[col] = df[col].astype("category")

    # Money stays float64 on purpose: float32 would round large amounts.
    return df


def main() -> None:
    log("=" * 70)
    log("DATA CLEANING AND VALIDATION REPORT (Python)")
    log("=" * 70)

    # ---------------- 1. Load ----------------
    if CLEAN_CSV.exists():
        log(f"Loading SQL-cleaned file: {CLEAN_CSV.name}")
        df = pd.read_csv(CLEAN_CSV)
        source = "MySQL"
    else:
        log("SQL output not found -> cleaning the raw CSV in pandas instead")
        df = clean_in_pandas(pd.read_csv(RAW_CSV))
        source = "pandas fallback"

    log(f"Rows: {len(df):,}   Columns: {df.shape[1]}   (cleaned by {source})")
    mem_before = df.memory_usage(deep=True).sum() / 1e6

    # ---------------- 2. Independent validation ----------------
    log("\n--- Validation checks (all should be 0) ---")
    checks = {
        "Missing values (all columns)": int(df.isna().sum().sum()),
        "Duplicate transaction IDs": int(df["transaction_id"].duplicated().sum()),
        "Negative amounts": int((df["amount"] < 0).sum()),
        "Unknown transaction types": int((~df["transaction_type"].isin(VALID_TYPES)).sum()),
        "Hours outside 0-23": int((~df["hour_of_day"].between(0, 23)).sum()),
        "Target not 0/1": int((~df["is_fraud"].isin([0, 1])).sum()),
    }
    for name, value in checks.items():
        log(f"  {name:<32} {value:>10,}   {'OK' if value == 0 else 'CHECK!'}")
    if any(checks.values()):
        raise ValueError("Validation failed - fix the cleaning step before continuing.")

    # ---------------- 3. Cross-check SQL vs pandas on the raw file ----------------
    if source == "MySQL" and RAW_CSV.exists():
        log("\n--- Cross-check: SQL cleaning vs pandas cleaning ---")
        raw = pd.read_csv(RAW_CSV)
        pandas_version = clean_in_pandas(raw)
        log(f"  Rows   -> SQL: {len(df):,}   pandas: {len(pandas_version):,}")
        log(f"  Frauds -> SQL: {int(df['is_fraud'].sum()):,}   pandas: {int(pandas_version['is_fraud'].sum()):,}")
        log("  Result: " + ("MATCH" if len(df) == len(pandas_version) else "MISMATCH - investigate"))

        # ---------------- 4. Excel sample of the ORIGINAL data ----------------
        log(f"\n--- Writing Excel sample of the original data ({EXCEL_SAMPLE_ROWS:,} rows) ---")
        sample = raw.sample(n=min(EXCEL_SAMPLE_ROWS, len(raw)), random_state=RANDOM_SEED).sort_index()
        sample.to_excel(EXCEL_SAMPLE, index=False, sheet_name="paysim_sample")
        log(f"  Saved {EXCEL_SAMPLE.name} (fraud rows in sample: {int(sample['isFraud'].sum())})")
        del raw, pandas_version, sample

    # ---------------- 5. Optimise and save ----------------
    df = optimise_dtypes(df)
    mem_after = df.memory_usage(deep=True).sum() / 1e6
    log(f"\nMemory: {mem_before:,.0f} MB -> {mem_after:,.0f} MB "
        f"({100 * (1 - mem_after / mem_before):.0f}% smaller)")

    df.to_parquet(CLEAN_PARQUET, index=False)
    log(f"Saved {CLEAN_PARQUET.name}")

    # ---------------- 6. Quick summary ----------------
    log("\n--- Summary ---")
    log(f"  Fraud rate: {100 * df['is_fraud'].mean():.4f}% "
        f"({int(df['is_fraud'].sum()):,} frauds out of {len(df):,})")
    log("  Fraud count by type:")
    for t, n in df.groupby("transaction_type", observed=True)["is_fraud"].sum().items():
        log(f"    {t:<10} {int(n):>8,}")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(report_lines))
    print(f"\nReport written to {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
