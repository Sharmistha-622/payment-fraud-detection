-- =============================================================================
-- 01b_build_clean_table.sql   (MySQL 8)
-- Builds the clean table WITHOUT the ROW_NUMBER() de-duplication step.
-- Why: the duplicate check in 01_load_and_clean.sql returned 0 duplicate rows,
-- and the window function over 11 columns x 6.3M rows used so much memory that
-- the laptop froze. Rule R1 is therefore satisfied by the check itself.
-- All other cleaning rules (R2-R8) are identical.
-- Run from Terminal:  mysql -u root < sql/01b_build_clean_table.sql
-- =============================================================================
USE fraud_db;
DROP TABLE IF EXISTS transactions_clean;

CREATE TABLE transactions_clean (PRIMARY KEY (transaction_id)) AS
SELECT
    row_id                                         AS transaction_id,
    step,
    ((step - 1) DIV 24) + 1                        AS day_of_month,      -- R5
    (step - 1) % 24                                AS hour_of_day,       -- R5
    CASE
        WHEN (step - 1) % 24 BETWEEN 0  AND 5  THEN 'Night (00-05)'
        WHEN (step - 1) % 24 BETWEEN 6  AND 11 THEN 'Morning (06-11)'
        WHEN (step - 1) % 24 BETWEEN 12 AND 17 THEN 'Afternoon (12-17)'
        ELSE                                        'Evening (18-23)'
    END                                            AS time_of_day,       -- R5
    UPPER(TRIM(type))                              AS transaction_type,  -- R4
    amount,
    CASE
        WHEN amount = 0          THEN '0. Zero'
        WHEN amount < 10000      THEN '1. < 10K'
        WHEN amount < 100000     THEN '2. 10K - 100K'
        WHEN amount < 1000000    THEN '3. 100K - 1M'
        ELSE                          '4. 1M+'
    END                                            AS amount_band,       -- R8
    TRIM(nameorig)                                 AS sender_id,
    oldbalanceorg                                  AS sender_balance_before,
    newbalanceorig                                 AS sender_balance_after,
    TRIM(namedest)                                 AS receiver_id,
    CASE WHEN LEFT(TRIM(namedest), 1) = 'M'
         THEN 'Merchant' ELSE 'Customer' END       AS receiver_type,     -- R6
    oldbalancedest                                 AS receiver_balance_before,
    newbalancedest                                 AS receiver_balance_after,
    ROUND(newbalanceorig + amount - oldbalanceorg, 2) AS sender_balance_error,    -- R7
    ROUND(oldbalancedest + amount - newbalancedest, 2) AS receiver_balance_error, -- R7
    CASE WHEN amount = 0 THEN 1 ELSE 0 END         AS is_zero_amount,    -- R3
    CASE WHEN oldbalanceorg > 0 AND newbalanceorig = 0
         THEN 1 ELSE 0 END                         AS sender_account_emptied,
    isfraud                                        AS is_fraud,
    isflaggedfraud                                 AS is_flagged_fraud
FROM raw_transactions
WHERE amount >= 0                                                        -- R2
  AND step BETWEEN 1 AND 744                                             -- R2
  AND isfraud IN (0, 1)                                                  -- R2
  AND UPPER(TRIM(type)) IN ('PAYMENT','TRANSFER','CASH_OUT','CASH_IN','DEBIT');

SELECT COUNT(*) AS clean_rows, SUM(is_fraud) AS clean_fraud FROM transactions_clean;