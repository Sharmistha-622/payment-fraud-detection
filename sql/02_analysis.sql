-- =============================================================================
-- 02_analysis.sql   (MySQL 8 / MySQL Workbench)
-- Digital Payment Fraud Detection | Author: Sharmistha Mazumdar
--
-- PURPOSE
--   Business questions answered with SQL on the clean table. These numbers feed
--   the README, the presentation and the Power BI dashboard.
--   SQL skills shown: aggregation, CASE, CTEs, window functions, subqueries, joins.
--
-- HOW TO RUN: open in MySQL Workbench and click Execute all (lightning bolt).
--   Each query opens its own result tab ("Result 1", "Result 2", ...).
--   Tip: select one query and press Cmd + Enter to run just that one.
-- =============================================================================

USE fraud_db;

-- ==== Q1. How big is the fraud problem overall? ====
SELECT
    COUNT(*)                                        AS total_transactions,
    SUM(is_fraud)                                   AS fraud_transactions,
    ROUND(100.0 * SUM(is_fraud) / COUNT(*), 4)                 AS fraud_rate_pct,
    ROUND(SUM(amount) / 1e9, 2)                     AS total_value_billions,
    ROUND(SUM(amount * is_fraud) / 1e9, 2)          AS fraud_value_billions,
    ROUND(100.0 * SUM(amount * is_fraud) / SUM(amount), 2) AS fraud_value_share_pct
FROM transactions_clean;


-- ==== Q2. Which transaction types carry fraud? ====
SELECT
    transaction_type,
    COUNT(*)                                        AS transactions,
    SUM(is_fraud)                                   AS frauds,
    ROUND(100.0 * SUM(is_fraud) / COUNT(*), 4)                 AS fraud_rate_pct,
    ROUND(100.0 * SUM(is_fraud) / SUM(SUM(is_fraud)) OVER (), 2) AS share_of_all_fraud_pct  -- window over groups
FROM transactions_clean
GROUP BY transaction_type
ORDER BY frauds DESC;


-- ==== Q3. Are fraudulent amounts different from genuine ones? (TRANSFER + CASH_OUT) ====
-- MySQL has no MEDIAN function, so we compute it with window functions:
-- number the rows in amount order, then take the middle one(s).
WITH ranked AS (
    SELECT
        CASE WHEN is_fraud = 1 THEN 'Fraud' ELSE 'Genuine' END AS class,
        amount,
        ROW_NUMBER() OVER (PARTITION BY is_fraud ORDER BY amount) AS rn,
        COUNT(*)     OVER (PARTITION BY is_fraud)                 AS n
    FROM transactions_clean
    WHERE transaction_type IN ('TRANSFER', 'CASH_OUT')
)
SELECT
    class,
    MAX(n)                                                         AS transactions,
    ROUND(AVG(amount), 0)                                          AS avg_amount,
    ROUND(AVG(CASE WHEN rn IN (FLOOR((n + 1) / 2), CEIL((n + 1) / 2))
                   THEN amount END), 0)                            AS median_amount,
    ROUND(MAX(amount), 0)                                          AS max_amount
FROM ranked
GROUP BY class;


-- ==== Q4. Fraud by hour of day: when do fraudsters strike? ====
SELECT
    hour_of_day,
    COUNT(*)                                        AS transactions,
    SUM(is_fraud)                                   AS frauds,
    ROUND(100.0 * SUM(is_fraud) / COUNT(*), 3)                 AS fraud_rate_pct
FROM transactions_clean
GROUP BY hour_of_day
ORDER BY hour_of_day;


-- ==== Q5. Fraud rate by time-of-day band ====
SELECT
    time_of_day,
    COUNT(*)                                        AS transactions,
    SUM(is_fraud)                                   AS frauds,
    ROUND(100.0 * SUM(is_fraud) / COUNT(*), 3)                 AS fraud_rate_pct
FROM transactions_clean
GROUP BY time_of_day
ORDER BY fraud_rate_pct DESC;


-- ==== Q6. How good is the OLD rule-based system (is_flagged_fraud)? ====
-- This is the benchmark our ML model has to beat.
WITH confusion AS (
    SELECT
        SUM(is_flagged_fraud = 1 AND is_fraud = 1) AS true_positives,
        SUM(is_flagged_fraud = 1 AND is_fraud = 0) AS false_positives,
        SUM(is_flagged_fraud = 0 AND is_fraud = 1) AS missed_frauds
    FROM transactions_clean
)
SELECT
    true_positives, false_positives, missed_frauds,
    ROUND(100.0 * true_positives / NULLIF(true_positives + missed_frauds, 0), 2)   AS recall_pct,
    ROUND(100.0 * true_positives / NULLIF(true_positives + false_positives, 0), 2) AS precision_pct
FROM confusion;


-- ==== Q7. The "account emptied" pattern: does fraud drain the whole balance? ====
SELECT
    CASE WHEN is_fraud = 1 THEN 'Fraud' ELSE 'Genuine' END AS class,
    COUNT(*)                                        AS transactions,
    ROUND(100.0 * SUM(sender_account_emptied) / COUNT(*), 2)   AS pct_sender_account_emptied
FROM transactions_clean
WHERE transaction_type IN ('TRANSFER', 'CASH_OUT')
GROUP BY class;


-- ==== Q8. Fraud by amount band ====
SELECT
    amount_band,
    COUNT(*)                                        AS transactions,
    SUM(is_fraud)                                   AS frauds,
    ROUND(100.0 * SUM(is_fraud) / COUNT(*), 3)                 AS fraud_rate_pct
FROM transactions_clean
GROUP BY amount_band
ORDER BY amount_band;


-- ==== Q9. Daily fraud losses with a running (cumulative) total ====
-- Window function: SUM(...) OVER (ORDER BY day) keeps adding day after day.
WITH daily AS (
    SELECT day_of_month,
           SUM(is_fraud)                AS frauds,
           SUM(amount * is_fraud)       AS fraud_loss
    FROM transactions_clean
    GROUP BY day_of_month
)
SELECT
    day_of_month,
    frauds,
    ROUND(fraud_loss / 1e6, 2)                                       AS fraud_loss_millions,
    ROUND(SUM(fraud_loss) OVER (ORDER BY day_of_month) / 1e6, 2)     AS cumulative_loss_millions,
    RANK() OVER (ORDER BY fraud_loss DESC)                           AS worst_day_rank
FROM daily
ORDER BY day_of_month;


-- ==== Q10. Top 10 largest fraudulent transactions ====
SELECT transaction_id, step, transaction_type, amount, sender_id, receiver_id
FROM transactions_clean
WHERE is_fraud = 1
ORDER BY amount DESC
LIMIT 10;


-- ==== Q11. Mule accounts: receivers that collected fraud more than once ====
-- A "money mule" is an account used to receive stolen money.
SELECT receiver_id,
       COUNT(*)                     AS fraud_transfers_received,
       ROUND(SUM(amount), 0)        AS total_received
FROM transactions_clean
WHERE is_fraud = 1
GROUP BY receiver_id
HAVING COUNT(*) > 1
ORDER BY fraud_transfers_received DESC, total_received DESC
LIMIT 10;


-- ==== Q12. Two-step fraud chain: TRANSFER then CASH_OUT of the same amount in the same hour ====
SELECT COUNT(*) AS matched_transfer_cashout_pairs
FROM transactions_clean t
JOIN transactions_clean c
  ON  c.step   = t.step
  AND c.amount = t.amount
  AND c.transaction_type = 'CASH_OUT'
  AND c.is_fraud = 1
WHERE t.transaction_type = 'TRANSFER'
  AND t.is_fraud = 1;
