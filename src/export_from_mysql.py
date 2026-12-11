"""
export_from_mysql.py
Digital Payment Fraud Detection | Author: Sharmistha Mazumdar

PURPOSE
    Bridge between the database and the rest of the pipeline. Reads the clean
    table built in MySQL (sql/01_load_and_clean.sql) and writes it to
    data/paysim_clean.csv, which Python, R and Power BI all use.

WHY A PYTHON SCRIPT?
    MySQL can only write files into a protected server folder (secure_file_priv),
    and the Workbench result grid cannot hold 6.3 million rows. Python connects
    to MySQL directly (like a real data pipeline) and streams the table out in
    chunks of 500,000 rows, so memory use stays low.

HOW TO RUN (from the project folder, venv active):
    pip install pymysql            # once
    python src/export_from_mysql.py
    It asks for your MySQL root password (just press Enter if you have none).
"""

import getpass
import os
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "paysim_clean.csv"
CHUNK_ROWS = 500_000

# Connection settings: change these if your MySQL setup is different
MYSQL_USER = os.getenv("MYSQL_USER", "root")
MYSQL_HOST = os.getenv("MYSQL_HOST", "localhost")
MYSQL_PORT = int(os.getenv("MYSQL_PORT", "3306"))
MYSQL_DB = "fraud_db"


def main() -> None:
    password = os.getenv("MYSQL_PASSWORD")
    if password is None:
        password = getpass.getpass(f"MySQL password for '{MYSQL_USER}' (Enter if none): ")

    # URL.create safely handles special characters in passwords
    url = URL.create("mysql+pymysql", username=MYSQL_USER, password=password or None,
                     host=MYSQL_HOST, port=MYSQL_PORT, database=MYSQL_DB)
    engine = create_engine(url)

    with engine.connect() as conn:
        total = conn.execute(text("SELECT COUNT(*) FROM transactions_clean")).scalar()
        print(f"Exporting {total:,} rows from MySQL table fraud_db.transactions_clean ...")

        written = 0
        query = text("SELECT * FROM transactions_clean ORDER BY transaction_id")
        # stream_results keeps only one chunk in memory at a time
        result = conn.execution_options(stream_results=True)
        for i, chunk in enumerate(pd.read_sql(query, result, chunksize=CHUNK_ROWS)):
            chunk.to_csv(OUT, mode="w" if i == 0 else "a", header=(i == 0), index=False)
            written += len(chunk)
            print(f"  {written:>10,} / {total:,} rows written")

    if written != total:
        raise RuntimeError("Row count mismatch - export incomplete.")
    print(f"Done. Saved {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1e6:,.0f} MB)")


if __name__ == "__main__":
    main()
