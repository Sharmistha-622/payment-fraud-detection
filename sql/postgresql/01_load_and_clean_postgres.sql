-- =============================================================================
-- 01_load_and_clean.sql
-- Digital Payment Fraud Detection | Author: Sharmistha Mazumdar
--
-- PURPOSE
--   Step 1 of the pipeline. Loads the raw PaySim CSV (6.3 million rows) into
--   PostgreSQL, runs data-quality checks, and builds a clean, analysis-ready
--   table that every later tool (Python, R, Power BI) uses.
--
-- WHY SQL FOR THIS STEP?
--   In real companies, transaction data lives in databases, not CSV files.
--   A database handles millions of rows without loading them all into memory,
--   and SQL makes every cleaning rule explicit and reviewable.
--
-- HOW TO RUN (from the project folder in Terminal):
--   createdb fraud_db                         -- only the first time
--   psql -d fraud_db -f sql/postgresql/01_load_and_clean_postgres.sql
-- =============================================================================

\timing on
\echo '================ STEP 1: LOAD RAW DATA ================'

-- 1.1 Raw table: an exact copy of the CSV. We never modify raw data;
--     cleaning always happens in a NEW table so we can trace every change.
DROP TABLE IF EXISTS raw_transactions CASCADE;

CREATE TABLE raw_transactions (
    row_id          BIGSERIAL PRIMARY KEY,   -- our own ID, keeps the original file order
    step            INTEGER,                 -- 1 step = 1 hour of simulation (744 = 31 days)
    type            TEXT,                    -- PAYMENT, TRANSFER, CASH_OUT, CASH_IN, DEBIT
    amount          NUMERIC(14,2),
    nameorig        TEXT,                    -- sender ID
    oldbalanceorg   NUMERIC(14,2),           -- sender balance before
    newbalanceorig  NUMERIC(14,2),           -- sender balance after
    namedest        TEXT,                    -- receiver ID (C = customer, M = merchant)
    oldbalancedest  NUMERIC(14,2),           -- receiver balance before
    newbalancedest  NUMERIC(14,2),           -- receiver balance after
    isfraud         SMALLINT,                -- TARGET: 1 = fraud, 0 = genuine
    isflaggedfraud  SMALLINT                 -- old rule-based system's flag
);

-- 1.2 \copy reads the CSV from YOUR Mac and streams it into the table.
--     The path is relative to the folder you run psql from (the project root).
\copy raw_transactions(step, type, amount, nameorig, oldbalanceorg, newbalanceorig, namedest, oldbalancedest, newbalancedest, isfraud, isflaggedfraud) FROM 'data/paysim.csv' WITH (FORMAT csv, HEADER true)

SELECT COUNT(*) AS rows_loaded FROM raw_transactions;


\echo '================ STEP 2: DATA QUALITY CHECKS ================'

-- 2.1 Missing values in every column (COUNT(*) - COUNT(col) = number of NULLs)
SELECT
    COUNT(*) - COUNT(step)           AS null_step,
    COUNT(*) - COUNT(type)           AS null_type,
    COUNT(*) - COUNT(amount)         AS null_amount,
    COUNT(*) - COUNT(nameorig)       AS null_nameorig,
    COUNT(*) - COUNT(oldbalanceorg)  AS null_oldbalanceorg,
    COUNT(*) - COUNT(newbalanceorig) AS null_newbalanceorig,
    COUNT(*) - COUNT(namedest)       AS null_namedest,
    COUNT(*) - COUNT(oldbalancedest) AS null_oldbalancedest,
    COUNT(*) - COUNT(newbalancedest) AS null_newbalancedest,
    COUNT(*) - COUNT(isfraud)        AS null_isfraud
FROM raw_transactions;

-- 2.2 Exact duplicate rows (same values in every column)
SELECT COUNT(*) AS duplicate_rows
FROM (
    SELECT step, type, amount, nameorig, oldbalanceorg, newbalanceorig,
           namedest, oldbalancedest, newbalancedest, isfraud, isflaggedfraud,
           COUNT(*) AS n
    FROM raw_transactions
    GROUP BY 1,2,3,4,5,6,7,8,9,10,11
    HAVING COUNT(*) > 1
) d;

-- 2.3 Invalid values: negative / zero amounts, unknown types, step out of range
SELECT
    SUM(CASE WHEN amount < 0  THEN 1 ELSE 0 END)                         AS negative_amounts,
    SUM(CASE WHEN amount = 0  THEN 1 ELSE 0 END)                         AS zero_amounts,
    SUM(CASE WHEN amount = 0 AND isfraud = 1 THEN 1 ELSE 0 END)          AS zero_amounts_that_are_fraud,
    SUM(CASE WHEN UPPER(TRIM(type)) NOT IN
        ('PAYMENT','TRANSFER','CASH_OUT','CASH_IN','DEBIT') THEN 1 ELSE 0 END) AS unknown_types,
    SUM(CASE WHEN step NOT BETWEEN 1 AND 744 THEN 1 ELSE 0 END)          AS step_out_of_range,
    SUM(CASE WHEN isfraud NOT IN (0,1) THEN 1 ELSE 0 END)                AS invalid_target
FROM raw_transactions;

-- 2.4 Merchants ('M...') never have balance information recorded.
--     Important to know: zeros here mean "unknown", not "empty account".
SELECT LEFT(namedest, 1) AS receiver_kind,
       COUNT(*) AS transactions,
       SUM(CASE WHEN oldbalancedest = 0 AND newbalancedest = 0 THEN 1 ELSE 0 END) AS both_balances_zero
FROM raw_transactions
GROUP BY 1;

-- 2.5 Balance inconsistencies: does "before - amount = after" hold for the sender?
--     (Only meaningful for money leaving the account.)
SELECT type,
       COUNT(*) AS transactions,
       SUM(CASE WHEN ABS(oldbalanceorg - amount - newbalanceorig) > 0.01 THEN 1 ELSE 0 END) AS sender_balance_mismatch
FROM raw_transactions
WHERE type IN ('TRANSFER','CASH_OUT','PAYMENT','DEBIT')
GROUP BY type
ORDER BY type;


\echo '================ STEP 3: BUILD CLEAN TABLE ================'

-- Cleaning rules applied (documented so anyone can audit them):
--   R1  Remove exact duplicate rows (keep the first occurrence).
--   R2  Remove rows with impossible values (negative amount, unknown type,
--       missing target, step outside 1-744).
--   R3  KEEP zero-amount rows but flag them: in PaySim they are all fraud,
--       so deleting them would hide fraud.
--   R4  Standardise text (trim + upper case) and use readable snake_case names.
--   R5  Derive time features: day of month, hour of day, time-of-day band.
--   R6  Derive receiver type (Customer / Merchant) from the ID prefix.
--   R7  Derive balance-error features (used later to study data leakage).
--   R8  Derive an amount band for the Power BI dashboard.

DROP TABLE IF EXISTS transactions_clean;

CREATE TABLE transactions_clean AS
WITH deduplicated AS (
    SELECT r.*,
           ROW_NUMBER() OVER (
               PARTITION BY step, type, amount, nameorig, oldbalanceorg, newbalanceorig,
                            namedest, oldbalancedest, newbalancedest, isfraud, isflaggedfraud
               ORDER BY row_id
           ) AS copy_number                                         -- R1
    FROM raw_transactions r
),
valid AS (
    SELECT *
    FROM deduplicated
    WHERE copy_number = 1                                           -- R1
      AND amount >= 0                                               -- R2
      AND step BETWEEN 1 AND 744                                    -- R2
      AND isfraud IN (0, 1)                                         -- R2
      AND UPPER(TRIM(type)) IN ('PAYMENT','TRANSFER','CASH_OUT','CASH_IN','DEBIT')
)
SELECT
    row_id                                         AS transaction_id,
    step,
    ((step - 1) / 24) + 1                          AS day_of_month,     -- R5 (integer division)
    (step - 1) % 24                                AS hour_of_day,      -- R5 (0-23)
    CASE
        WHEN (step - 1) % 24 BETWEEN 0  AND 5  THEN 'Night (00-05)'
        WHEN (step - 1) % 24 BETWEEN 6  AND 11 THEN 'Morning (06-11)'
        WHEN (step - 1) % 24 BETWEEN 12 AND 17 THEN 'Afternoon (12-17)'
        ELSE                                        'Evening (18-23)'
    END                                            AS time_of_day,      -- R5
    UPPER(TRIM(type))                              AS transaction_type, -- R4
    amount,
    CASE
        WHEN amount = 0          THEN '0. Zero'
        WHEN amount < 10000      THEN '1. < 10K'
        WHEN amount < 100000     THEN '2. 10K - 100K'
        WHEN amount < 1000000    THEN '3. 100K - 1M'
        ELSE                          '4. 1M+'
    END                                            AS amount_band,      -- R8
    TRIM(nameorig)                                 AS sender_id,
    oldbalanceorg                                  AS sender_balance_before,
    newbalanceorig                                 AS sender_balance_after,
    TRIM(namedest)                                 AS receiver_id,
    CASE WHEN LEFT(TRIM(namedest), 1) = 'M'
         THEN 'Merchant' ELSE 'Customer' END       AS receiver_type,    -- R6
    oldbalancedest                                 AS receiver_balance_before,
    newbalancedest                                 AS receiver_balance_after,
    -- R7: how far the recorded balances are from what the maths says they should be
    ROUND(newbalanceorig + amount - oldbalanceorg, 2) AS sender_balance_error,
    ROUND(oldbalancedest + amount - newbalancedest, 2) AS receiver_balance_error,
    CASE WHEN amount = 0 THEN 1 ELSE 0 END         AS is_zero_amount,   -- R3
    CASE WHEN oldbalanceorg > 0 AND newbalanceorig = 0
         THEN 1 ELSE 0 END                         AS sender_account_emptied,
    isfraud                                        AS is_fraud,
    isflaggedfraud                                 AS is_flagged_fraud
FROM valid;

-- Indexes make the analysis queries in 02_analysis.sql much faster
CREATE INDEX idx_clean_fraud ON transactions_clean (is_fraud);
CREATE INDEX idx_clean_type  ON transactions_clean (transaction_type);
CREATE INDEX idx_clean_step  ON transactions_clean (step);
ANALYZE transactions_clean;


\echo '================ STEP 4: VALIDATE THE CLEAN TABLE ================'

-- Row counts before vs after cleaning: every removed row must be explained
SELECT
    (SELECT COUNT(*) FROM raw_transactions)                        AS raw_rows,
    (SELECT COUNT(*) FROM transactions_clean)                      AS clean_rows,
    (SELECT COUNT(*) FROM raw_transactions)
      - (SELECT COUNT(*) FROM transactions_clean)                  AS rows_removed,
    (SELECT SUM(isfraud)  FROM raw_transactions)                   AS raw_fraud,
    (SELECT SUM(is_fraud) FROM transactions_clean)                 AS clean_fraud;

-- Fraud must still be present after cleaning, and the rate should look sensible
SELECT ROUND(100.0 * AVG(is_fraud), 4) AS fraud_rate_percent FROM transactions_clean;


\echo '================ STEP 5: EXPORT FOR PYTHON, R AND POWER BI ================'

\copy (SELECT * FROM transactions_clean ORDER BY transaction_id) TO 'data/paysim_clean.csv' WITH (FORMAT csv, HEADER true)

\echo 'Done. Clean file written to data/paysim_clean.csv'
