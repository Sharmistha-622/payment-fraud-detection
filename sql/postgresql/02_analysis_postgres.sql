-- =============================================================================
-- 02_analysis.sql
-- Digital Payment Fraud Detection | Author: Sharmistha Mazumdar
--
-- PURPOSE
--   Business questions answered with SQL on the clean table. These numbers feed
--   the README, the presentation and the Power BI dashboard.
--   SQL skills shown: aggregation, CASE, CTEs, window functions, subqueries.
--
-- HOW TO RUN:
--   psql -d fraud_db -f sql/postgresql/02_analysis_postgres.sql
--   (to save the output too:  psql -d fraud_db -f sql/postgresql/02_analysis_postgres.sql > reports/sql_results.txt)
-- =============================================================================

\echo '==== Q1. How big is the fraud problem overall? ===='
SELECT
    COUNT(*)                                        AS total_transactions,
    SUM(is_fraud)                                   AS fraud_transactions,
    ROUND(100.0 * AVG(is_fraud), 4)                 AS fraud_rate_pct,
    ROUND(SUM(amount) / 1e9, 2)                     AS total_value_billions,
    ROUND(SUM(amount * is_fraud) / 1e9, 2)          AS fraud_value_billions,
    ROUND(100.0 * SUM(amount * is_fraud) / SUM(amount), 2) AS fraud_value_share_pct
FROM transactions_clean;


\echo '==== Q2. Which transaction types carry fraud? ===='
SELECT
    transaction_type,
    COUNT(*)                                        AS transactions,
    SUM(is_fraud)                                   AS frauds,
    ROUND(100.0 * AVG(is_fraud), 4)                 AS fraud_rate_pct,
    ROUND(100.0 * SUM(is_fraud) / SUM(SUM(is_fraud)) OVER (), 2) AS share_of_all_fraud_pct  -- window over groups
FROM transactions_clean
GROUP BY transaction_type
ORDER BY frauds DESC;


\echo '==== Q3. Are fraudulent amounts different from genuine ones? (TRANSFER + CASH_OUT) ===='
SELECT
    CASE WHEN is_fraud = 1 THEN 'Fraud' ELSE 'Genuine' END AS class,
    COUNT(*)                                        AS transactions,
    ROUND(AVG(amount), 0)                           AS avg_amount,
    ROUND(PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY amount)::numeric, 0) AS median_amount,
    ROUND(MAX(amount), 0)                           AS max_amount
FROM transactions_clean
WHERE transaction_type IN ('TRANSFER', 'CASH_OUT')
GROUP BY 1;


\echo '==== Q4. Fraud by hour of day: when do fraudsters strike? ===='
SELECT
    hour_of_day,
    COUNT(*)                                        AS transactions,
    SUM(is_fraud)                                   AS frauds,
    ROUND(100.0 * AVG(is_fraud), 3)                 AS fraud_rate_pct
FROM transactions_clean
GROUP BY hour_of_day
ORDER BY hour_of_day;


\echo '==== Q5. Fraud rate by time-of-day band ===='
SELECT
    time_of_day,
    COUNT(*)                                        AS transactions,
    SUM(is_fraud)                                   AS frauds,
    ROUND(100.0 * AVG(is_fraud), 3)                 AS fraud_rate_pct
FROM transactions_clean
GROUP BY time_of_day
ORDER BY fraud_rate_pct DESC;


\echo '==== Q6. How good is the OLD rule-based system (is_flagged_fraud)? ===='
-- This is the benchmark our ML model has to beat.
WITH confusion AS (
    SELECT
        SUM(CASE WHEN is_flagged_fraud = 1 AND is_fraud = 1 THEN 1 ELSE 0 END) AS true_positives,
        SUM(CASE WHEN is_flagged_fraud = 1 AND is_fraud = 0 THEN 1 ELSE 0 END) AS false_positives,
        SUM(CASE WHEN is_flagged_fraud = 0 AND is_fraud = 1 THEN 1 ELSE 0 END) AS missed_frauds
    FROM transactions_clean
)
SELECT
    true_positives, false_positives, missed_frauds,
    ROUND(100.0 * true_positives / NULLIF(true_positives + missed_frauds, 0), 2)   AS recall_pct,
    ROUND(100.0 * true_positives / NULLIF(true_positives + false_positives, 0), 2) AS precision_pct
FROM confusion;


\echo '==== Q7. The "account emptied" pattern: does fraud drain the whole balance? ===='
SELECT
    CASE WHEN is_fraud = 1 THEN 'Fraud' ELSE 'Genuine' END AS class,
    COUNT(*)                                        AS transactions,
    ROUND(100.0 * AVG(sender_account_emptied), 2)   AS pct_sender_account_emptied
FROM transactions_clean
WHERE transaction_type IN ('TRANSFER', 'CASH_OUT')
GROUP BY 1;


\echo '==== Q8. Fraud by amount band ===='
SELECT
    amount_band,
    COUNT(*)                                        AS transactions,
    SUM(is_fraud)                                   AS frauds,
    ROUND(100.0 * AVG(is_fraud), 3)                 AS fraud_rate_pct
FROM transactions_clean
GROUP BY amount_band
ORDER BY amount_band;


\echo '==== Q9. Daily fraud losses with a running (cumulative) total ===='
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


\echo '==== Q10. Top 10 largest fraudulent transactions ===='
SELECT transaction_id, step, transaction_type, amount, sender_id, receiver_id
FROM transactions_clean
WHERE is_fraud = 1
ORDER BY amount DESC
LIMIT 10;


\echo '==== Q11. Mule accounts: receivers that collected fraud more than once ===='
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


\echo '==== Q12. Two-step fraud chain: TRANSFER followed by CASH_OUT of the same amount in the same hour ===='
SELECT COUNT(*) AS matched_transfer_cashout_pairs
FROM transactions_clean t
JOIN transactions_clean c
  ON  c.step   = t.step
  AND c.amount = t.amount
  AND c.transaction_type = 'CASH_OUT'
WHERE t.transaction_type = 'TRANSFER'
  AND t.is_fraud = 1
  AND c.is_fraud = 1;
