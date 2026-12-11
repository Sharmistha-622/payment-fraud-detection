-- =============================================================================
-- 01_load_and_clean.sql   (MySQL 8 / MySQL Workbench)
-- Digital Payment Fraud Detection | Author: Sharmistha Mazumdar
--
-- PURPOSE
--   Step 1 of the pipeline. Loads the raw PaySim CSV (6.3 million rows) into
--   MySQL, runs data-quality checks, and builds a clean, analysis-ready table
--   that every later tool (Python, R, Power BI) uses.
--
-- WHY SQL FOR THIS STEP?
--   In real companies, transaction data lives in databases, not CSV files.
--   A database handles millions of rows without loading them all into memory,
--   and SQL makes every cleaning rule explicit and reviewable.
--
-- HOW TO RUN IN MYSQL WORKBENCH
--   1. Open this file (File > Open SQL Script).
--   2. Check the file path in STEP 1.2 matches your Mac.
--   3. Click the lightning-bolt icon (Execute all). Each SELECT opens its own
--      result tab at the bottom: screenshot those for the submission.
--   Total run time on 6.3M rows: roughly 3-8 minutes.
-- =============================================================================

-- ======================= STEP 0: DATABASE =======================
CREATE DATABASE IF NOT EXISTS fraud_db;
USE fraud_db;


-- ======================= STEP 1: LOAD RAW DATA =======================

-- 1.1 Raw table: an exact copy of the CSV. We never modify raw data;
--     cleaning always happens in a NEW table so every change is traceable.
/* -- skipped: data already loaded from Terminal
DROP TABLE IF EXISTS raw_transactions;

CREATE TABLE raw_transactions (
    row_id          BIGINT AUTO_INCREMENT PRIMARY KEY,  -- our own ID, keeps file order
    step            INT,                 -- 1 step = 1 hour of simulation (744 = 31 days)
    type            VARCHAR(20),         -- PAYMENT, TRANSFER, CASH_OUT, CASH_IN, DEBIT
    amount          DECIMAL(14,2),
    nameorig        VARCHAR(20),         -- sender ID
    oldbalanceorg   DECIMAL(14,2),       -- sender balance before
    newbalanceorig  DECIMAL(14,2),       -- sender balance after
    namedest        VARCHAR(20),         -- receiver ID (C = customer, M = merchant)
    oldbalancedest  DECIMAL(14,2),       -- receiver balance before
    newbalancedest  DECIMAL(14,2),       -- receiver balance after
    isfraud         TINYINT,             -- TARGET: 1 = fraud, 0 = genuine
    isflaggedfraud  TINYINT              -- old rule-based system's flag
);

-- 1.2 LOAD DATA LOCAL INFILE streams the CSV from your Mac into the table.
--     It is ~100x faster than Workbench's "Table Data Import Wizard".
--     Change the path if your project folder is somewhere else.
LOAD DATA LOCAL INFILE '/Users/navgurukul/payment-fraud-detection/data/paysim.csv'
INTO TABLE raw_transactions
FIELDS TERMINATED BY ','
LINES TERMINATED BY '\n'
IGNORE 1 LINES                                   -- skip the header row
(step, type, amount, nameorig, oldbalanceorg, newbalanceorig,
 namedest, oldbalancedest, newbalancedest, isfraud, isflaggedfraud);
*/
SELECT COUNT(*) AS rows_loaded FROM raw_transactions;


-- ======================= STEP 2: DATA QUALITY CHECKS =======================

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
SELECT COUNT(*) AS duplicate_groups
FROM (
    SELECT step, type, amount, nameorig, oldbalanceorg, newbalanceorig,
           namedest, oldbalancedest, newbalancedest, isfraud, isflaggedfraud
    FROM raw_transactions
    GROUP BY step, type, amount, nameorig, oldbalanceorg, newbalanceorig,
             namedest, oldbalancedest, newbalancedest, isfraud, isflaggedfraud
    HAVING COUNT(*) > 1
) AS d;

-- 2.3 Invalid values: negative / zero amounts, unknown types, step out of range
SELECT
    SUM(amount < 0)                                     AS negative_amounts,
    SUM(amount = 0)                                     AS zero_amounts,
    SUM(amount = 0 AND isfraud = 1)                     AS zero_amounts_that_are_fraud,
    SUM(UPPER(TRIM(type)) NOT IN
        ('PAYMENT','TRANSFER','CASH_OUT','CASH_IN','DEBIT')) AS unknown_types,
    SUM(step NOT BETWEEN 1 AND 744)                     AS step_out_of_range,
    SUM(isfraud NOT IN (0,1))                           AS invalid_target
FROM raw_transactions;
-- (In MySQL a true condition equals 1, so SUM(condition) counts matching rows.)

-- 2.4 Merchants ('M...') never have balance information recorded.
--     Zeros here mean "unknown", not "empty account".
SELECT LEFT(namedest, 1)                                AS receiver_kind,
       COUNT(*)                                         AS transactions,
       SUM(oldbalancedest = 0 AND newbalancedest = 0)   AS both_balances_zero
FROM raw_transactions
GROUP BY LEFT(namedest, 1);

-- 2.5 Balance inconsistencies: does "before - amount = after" hold for the sender?
SELECT type,
       COUNT(*)                                                     AS transactions,
       SUM(ABS(oldbalanceorg - amount - newbalanceorig) > 0.01)      AS sender_balance_mismatch
FROM raw_transactions
WHERE type IN ('TRANSFER','CASH_OUT','PAYMENT','DEBIT')
GROUP BY type
ORDER BY type;


-- ======================= STEP 3: BUILD CLEAN TABLE =======================
-- Cleaning rules applied (documented so anyone can audit them):
--   R1  Remove exact duplicate rows (keep the first occurrence).
--   R2  Remove rows with impossible values (negative amount, unknown type,
--       invalid target, step outside 1-744).
--   R3  KEEP zero-amount rows but flag them: in PaySim they are all fraud,
--       so deleting them would hide fraud.
--   R4  Standardise text (trim + upper case) and use readable snake_case names.
--   R5  Derive time features: day of month, hour of day, time-of-day band.
--   R6  Derive receiver type (Customer / Merchant) from the ID prefix.
--   R7  Derive balance-error features (used later to study data leakage).
--   R8  Derive an amount band for the Power BI dashboard.

DROP TABLE IF EXISTS transactions_clean;

CREATE TABLE transactions_clean AS
SELECT
    row_id                                         AS transaction_id,
    step,
    ((step - 1) DIV 24) + 1                        AS day_of_month,     -- R5 (integer division)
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
    ROUND(newbalanceorig + amount - oldbalanceorg, 2) AS sender_balance_error,   -- R7
    ROUND(oldbalancedest + amount - newbalancedest, 2) AS receiver_balance_error, -- R7
    CASE WHEN amount = 0 THEN 1 ELSE 0 END         AS is_zero_amount,   -- R3
    CASE WHEN oldbalanceorg > 0 AND newbalanceorig = 0
         THEN 1 ELSE 0 END                         AS sender_account_emptied,
    isfraud                                        AS is_fraud,
    isflaggedfraud                                 AS is_flagged_fraud
FROM (
    -- R1: number each copy of identical rows; copy 1 is kept
    SELECT r.*,
           ROW_NUMBER() OVER (
               PARTITION BY step, type, amount, nameorig, oldbalanceorg, newbalanceorig,
                            namedest, oldbalancedest, newbalancedest, isfraud, isflaggedfraud
               ORDER BY row_id) AS copy_number
    FROM raw_transactions r
) AS deduplicated
WHERE copy_number = 1                                              -- R1
  AND amount >= 0                                                  -- R2
  AND step BETWEEN 1 AND 744                                       -- R2
  AND isfraud IN (0, 1)                                            -- R2
  AND UPPER(TRIM(type)) IN ('PAYMENT','TRANSFER','CASH_OUT','CASH_IN','DEBIT');

-- Primary key + indexes make the analysis queries and the export much faster
ALTER TABLE transactions_clean ADD PRIMARY KEY (transaction_id);
CREATE INDEX idx_clean_fraud ON transactions_clean (is_fraud);
CREATE INDEX idx_clean_type  ON transactions_clean (transaction_type);
CREATE INDEX idx_clean_step  ON transactions_clean (step);


-- ======================= STEP 4: VALIDATE THE CLEAN TABLE =======================

-- Row counts before vs after cleaning: every removed row must be explained
SELECT
    (SELECT COUNT(*) FROM raw_transactions)                        AS raw_rows,
    (SELECT COUNT(*) FROM transactions_clean)                      AS clean_rows,
    (SELECT COUNT(*) FROM raw_transactions)
      - (SELECT COUNT(*) FROM transactions_clean)                  AS rows_removed,
    (SELECT SUM(isfraud)  FROM raw_transactions)                   AS raw_fraud,
    (SELECT SUM(is_fraud) FROM transactions_clean)                 AS clean_fraud;

-- Fraud must still be present after cleaning, and the rate should look sensible
SELECT ROUND(100.0 * SUM(is_fraud) / COUNT(*), 4) AS fraud_rate_percent FROM transactions_clean;

-- Preview of the finished table
SELECT * FROM transactions_clean ORDER BY transaction_id LIMIT 20;

-- STEP 5 (export for Python, R and Power BI) is done by src/export_from_mysql.py,
-- because MySQL can only write files into a protected server folder.
