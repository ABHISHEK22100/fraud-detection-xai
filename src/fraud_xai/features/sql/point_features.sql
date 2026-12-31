-- Point-in-time features for one transaction already inserted into `transactions`.
-- Same definitions as batch_features.sql, written as correlated history lookups
-- so a live scorer does not recompute windows for the whole table.
--
-- The engineer module injects transaction_id as a validated integer literal.
-- A prepared-statement placeholder is not used here.

WITH current_tx AS (
    SELECT
        transaction_id,
        tx_datetime,
        tx_datetime + (transaction_id * INTERVAL 1 MICROSECOND) AS tx_order,
        customer_id,
        terminal_id,
        amount,
        tx_time_days,
        is_fraud,
        fraud_scenario
    FROM transactions
    WHERE transaction_id = {transaction_id}
),
hist AS (
    SELECT
        t.*,
        t.tx_datetime + (t.transaction_id * INTERVAL 1 MICROSECOND) AS tx_order
    FROM transactions t
),
cust_prev AS (
    SELECT h.*
    FROM hist h
    CROSS JOIN current_tx c
    WHERE h.customer_id = c.customer_id
      AND h.tx_order < c.tx_order
),
term_prev AS (
    SELECT h.*
    FROM hist h
    CROSS JOIN current_tx c
    WHERE h.terminal_id = c.terminal_id
      AND h.tx_order < c.tx_order
)
SELECT
    c.transaction_id,
    c.tx_datetime,
    c.customer_id,
    c.terminal_id,
    c.tx_time_days,
    c.is_fraud,
    c.fraud_scenario,
    c.amount,
    LN(1.0 + c.amount) AS amount_log,
    CAST(EXTRACT(HOUR FROM c.tx_datetime) AS INTEGER) AS hour,
    CAST(EXTRACT(DOW FROM c.tx_datetime) AS INTEGER) AS day_of_week,
    CASE WHEN CAST(EXTRACT(DOW FROM c.tx_datetime) AS INTEGER) IN (0, 6) THEN 1 ELSE 0 END AS is_weekend,
    CASE
        WHEN CAST(EXTRACT(HOUR FROM c.tx_datetime) AS INTEGER) < 6
          OR CAST(EXTRACT(HOUR FROM c.tx_datetime) AS INTEGER) >= 22
        THEN 1 ELSE 0
    END AS is_night,
    (SELECT COUNT(*) FROM cust_prev p WHERE p.tx_datetime >= c.tx_datetime - INTERVAL 1 HOUR) AS cust_tx_count_1h,
    (SELECT COUNT(*) FROM cust_prev p WHERE p.tx_datetime >= c.tx_datetime - INTERVAL 24 HOUR) AS cust_tx_count_24h,
    (SELECT COUNT(*) FROM cust_prev p WHERE p.tx_datetime >= c.tx_datetime - INTERVAL 7 DAY) AS cust_tx_count_7d,
    COALESCE(
        (SELECT AVG(p.amount) FROM cust_prev p WHERE p.tx_datetime >= c.tx_datetime - INTERVAL 7 DAY),
        c.amount
    ) AS cust_avg_amount_7d,
    COALESCE(
        (SELECT AVG(p.amount) FROM cust_prev p WHERE p.tx_datetime >= c.tx_datetime - INTERVAL 30 DAY),
        c.amount
    ) AS cust_avg_amount_30d,
    COALESCE(
        c.amount / NULLIF(
            COALESCE(
                (SELECT AVG(p.amount) FROM cust_prev p WHERE p.tx_datetime >= c.tx_datetime - INTERVAL 7 DAY),
                c.amount
            ),
            0
        ),
        1.0
    ) AS amount_to_cust_avg_7d,
    COALESCE(
        c.amount / NULLIF(
            COALESCE(
                (SELECT AVG(p.amount) FROM cust_prev p WHERE p.tx_datetime >= c.tx_datetime - INTERVAL 30 DAY),
                c.amount
            ),
            0
        ),
        1.0
    ) AS amount_to_cust_avg_30d,
    CASE
        WHEN (SELECT COUNT(*) FROM cust_prev p WHERE p.tx_datetime >= c.tx_datetime - INTERVAL 30 DAY) < 2
        THEN 0.0
        ELSE COALESCE(
            (c.amount - (SELECT AVG(p.amount) FROM cust_prev p WHERE p.tx_datetime >= c.tx_datetime - INTERVAL 30 DAY))
            / NULLIF(
                (SELECT STDDEV_POP(p.amount) FROM cust_prev p WHERE p.tx_datetime >= c.tx_datetime - INTERVAL 30 DAY),
                0
            ),
            0.0
        )
    END AS amount_zscore_30d,
    COALESCE(
        (
            SELECT EPOCH(c.tx_datetime - p.tx_datetime)
            FROM cust_prev p
            ORDER BY p.tx_order DESC
            LIMIT 1
        ),
        7 * 86400
    ) AS seconds_since_cust_prev_tx,
    (SELECT COUNT(*) FROM term_prev p WHERE p.tx_datetime >= c.tx_datetime - INTERVAL 24 HOUR) AS term_tx_count_24h,
    (SELECT COUNT(*) FROM term_prev p WHERE p.tx_datetime >= c.tx_datetime - INTERVAL 7 DAY) AS term_tx_count_7d,
    COALESCE(
        (SELECT AVG(p.amount) FROM term_prev p WHERE p.tx_datetime >= c.tx_datetime - INTERVAL 7 DAY),
        c.amount
    ) AS term_avg_amount_7d,
    COALESCE(
        c.amount / NULLIF(
            COALESCE(
                (SELECT AVG(p.amount) FROM term_prev p WHERE p.tx_datetime >= c.tx_datetime - INTERVAL 7 DAY),
                c.amount
            ),
            0
        ),
        1.0
    ) AS amount_to_term_avg_7d,
    (
        SELECT COUNT(*)
        FROM term_prev p
        WHERE p.tx_datetime <= c.tx_datetime - INTERVAL 7 DAY
          AND p.tx_datetime >= c.tx_datetime - INTERVAL 35 DAY
    ) AS term_tx_count_delayed,
    (
        SELECT COALESCE(SUM(p.is_fraud), 0)
        FROM term_prev p
        WHERE p.tx_datetime <= c.tx_datetime - INTERVAL 7 DAY
          AND p.tx_datetime >= c.tx_datetime - INTERVAL 35 DAY
    ) AS term_fraud_count_delayed,
    CASE
        WHEN (
            SELECT COUNT(*)
            FROM term_prev p
            WHERE p.tx_datetime <= c.tx_datetime - INTERVAL 7 DAY
              AND p.tx_datetime >= c.tx_datetime - INTERVAL 35 DAY
        ) = 0 THEN 0.0
        ELSE (
            SELECT COALESCE(SUM(p.is_fraud), 0)::DOUBLE / COUNT(*)
            FROM term_prev p
            WHERE p.tx_datetime <= c.tx_datetime - INTERVAL 7 DAY
              AND p.tx_datetime >= c.tx_datetime - INTERVAL 35 DAY
        )
    END AS term_fraud_rate_delayed,
    (
        SELECT COALESCE(SUM(p.is_fraud), 0)
        FROM cust_prev p
        WHERE p.tx_datetime <= c.tx_datetime - INTERVAL 7 DAY
          AND p.tx_datetime >= c.tx_datetime - INTERVAL 35 DAY
    ) AS cust_fraud_count_delayed
FROM current_tx c
