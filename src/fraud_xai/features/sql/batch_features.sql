-- Batch feature engineering for every row in `transactions`.
--
-- Ordering uses tx_datetime plus transaction_id microseconds so two payments
-- in the same second still have a strict past. RANGE windows in DuckDB accept
-- only one ORDER BY expression, which is why the order key is precomputed.
--
-- Every rolling aggregate includes the current row and then subtracts it, so
-- the current amount and the current label never enter a historical feature.

WITH ordered AS (
    SELECT
        transaction_id,
        tx_datetime,
        tx_datetime + (transaction_id * INTERVAL 1 MICROSECOND) AS tx_order,
        customer_id,
        terminal_id,
        amount,
        tx_time_days,
        is_fraud,
        fraud_scenario,
        CAST(EXTRACT(HOUR FROM tx_datetime) AS INTEGER) AS hour,
        CAST(EXTRACT(DOW FROM tx_datetime) AS INTEGER) AS day_of_week
    FROM transactions
),
windowed AS (
    SELECT
        transaction_id,
        tx_datetime,
        customer_id,
        terminal_id,
        amount,
        tx_time_days,
        is_fraud,
        fraud_scenario,
        hour,
        day_of_week,
        CASE WHEN day_of_week IN (0, 6) THEN 1 ELSE 0 END AS is_weekend,
        CASE WHEN hour < 6 OR hour >= 22 THEN 1 ELSE 0 END AS is_night,
        LN(1.0 + amount) AS amount_log,

        COUNT(*) OVER cust_1h - 1 AS cust_tx_count_1h,
        COUNT(*) OVER cust_24h - 1 AS cust_tx_count_24h,
        COUNT(*) OVER cust_7d - 1 AS cust_tx_count_7d,

        (SUM(amount) OVER cust_7d - amount)
            / NULLIF(COUNT(*) OVER cust_7d - 1, 0) AS cust_avg_amount_7d_raw,
        (SUM(amount) OVER cust_30d - amount)
            / NULLIF(COUNT(*) OVER cust_30d - 1, 0) AS cust_avg_amount_30d_raw,
        (SUM(amount * amount) OVER cust_30d - amount * amount)
            / NULLIF(COUNT(*) OVER cust_30d - 1, 0) AS cust_avg_sq_amount_30d_raw,

        EPOCH(
            tx_datetime - LAG(tx_datetime) OVER (
                PARTITION BY customer_id ORDER BY tx_order
            )
        ) AS seconds_since_cust_prev_tx_raw,

        COUNT(*) OVER term_24h - 1 AS term_tx_count_24h,
        COUNT(*) OVER term_7d - 1 AS term_tx_count_7d,
        (SUM(amount) OVER term_7d - amount)
            / NULLIF(COUNT(*) OVER term_7d - 1, 0) AS term_avg_amount_7d_raw,

        COALESCE(COUNT(*) OVER term_delayed, 0) AS term_tx_count_delayed,
        COALESCE(SUM(is_fraud) OVER term_delayed, 0) AS term_fraud_count_delayed,
        COALESCE(SUM(is_fraud) OVER cust_delayed, 0) AS cust_fraud_count_delayed
    FROM ordered
    WINDOW
        cust_1h AS (
            PARTITION BY customer_id ORDER BY tx_order
            RANGE BETWEEN INTERVAL 1 HOUR PRECEDING AND CURRENT ROW
        ),
        cust_24h AS (
            PARTITION BY customer_id ORDER BY tx_order
            RANGE BETWEEN INTERVAL 24 HOUR PRECEDING AND CURRENT ROW
        ),
        cust_7d AS (
            PARTITION BY customer_id ORDER BY tx_order
            RANGE BETWEEN INTERVAL 7 DAY PRECEDING AND CURRENT ROW
        ),
        cust_30d AS (
            PARTITION BY customer_id ORDER BY tx_order
            RANGE BETWEEN INTERVAL 30 DAY PRECEDING AND CURRENT ROW
        ),
        term_24h AS (
            PARTITION BY terminal_id ORDER BY tx_order
            RANGE BETWEEN INTERVAL 24 HOUR PRECEDING AND CURRENT ROW
        ),
        term_7d AS (
            PARTITION BY terminal_id ORDER BY tx_order
            RANGE BETWEEN INTERVAL 7 DAY PRECEDING AND CURRENT ROW
        ),
        -- Labels become usable only after LABEL_DELAY_DAYS (7). The lookback
        -- is 28 days, so the window is [t-35d, t-7d].
        term_delayed AS (
            PARTITION BY terminal_id ORDER BY tx_order
            RANGE BETWEEN INTERVAL 35 DAY PRECEDING AND INTERVAL 7 DAY PRECEDING
        ),
        cust_delayed AS (
            PARTITION BY customer_id ORDER BY tx_order
            RANGE BETWEEN INTERVAL 35 DAY PRECEDING AND INTERVAL 7 DAY PRECEDING
        )
)
SELECT
    transaction_id,
    tx_datetime,
    customer_id,
    terminal_id,
    tx_time_days,
    is_fraud,
    fraud_scenario,
    amount,
    amount_log,
    hour,
    day_of_week,
    is_weekend,
    is_night,
    cust_tx_count_1h,
    cust_tx_count_24h,
    cust_tx_count_7d,
    COALESCE(cust_avg_amount_7d_raw, amount) AS cust_avg_amount_7d,
    COALESCE(cust_avg_amount_30d_raw, amount) AS cust_avg_amount_30d,
    COALESCE(amount / NULLIF(COALESCE(cust_avg_amount_7d_raw, amount), 0), 1.0) AS amount_to_cust_avg_7d,
    COALESCE(amount / NULLIF(COALESCE(cust_avg_amount_30d_raw, amount), 0), 1.0) AS amount_to_cust_avg_30d,
    CASE
        WHEN cust_avg_amount_30d_raw IS NULL THEN 0.0
        WHEN (
            cust_avg_sq_amount_30d_raw - cust_avg_amount_30d_raw * cust_avg_amount_30d_raw
        ) <= 1e-9 THEN 0.0
        ELSE (amount - cust_avg_amount_30d_raw) / SQRT(
            cust_avg_sq_amount_30d_raw - cust_avg_amount_30d_raw * cust_avg_amount_30d_raw
        )
    END AS amount_zscore_30d,
    COALESCE(seconds_since_cust_prev_tx_raw, 7 * 86400) AS seconds_since_cust_prev_tx,
    term_tx_count_24h,
    term_tx_count_7d,
    COALESCE(term_avg_amount_7d_raw, amount) AS term_avg_amount_7d,
    COALESCE(amount / NULLIF(COALESCE(term_avg_amount_7d_raw, amount), 0), 1.0) AS amount_to_term_avg_7d,
    term_tx_count_delayed,
    term_fraud_count_delayed,
    CASE
        WHEN term_tx_count_delayed = 0 THEN 0.0
        ELSE term_fraud_count_delayed::DOUBLE / term_tx_count_delayed
    END AS term_fraud_rate_delayed,
    cust_fraud_count_delayed
FROM windowed
ORDER BY transaction_id
