-- Behavioural features + RFM, computed in the warehouse. One row per customer.
DROP TABLE IF EXISTS {schema}.customer_features;

CREATE TABLE {schema}.customer_features AS
WITH history AS (
    SELECT customer_id, end_balance, credits, debits,
           DENSE_RANK() OVER (ORDER BY TO_DATE(month, 'YYYY-MM') DESC) AS months_ago   -- 1 = latest month
    FROM {schema}.monthly_history
),
behaviour AS (
    SELECT customer_id,
           -- recent 3 months vs the 3 before: is money leaving?
           AVG(end_balance) FILTER (WHERE months_ago <= 3)
             / NULLIF(AVG(end_balance) FILTER (WHERE months_ago BETWEEN 4 AND 6), 0)            AS balance_ratio_3v3,
           -- least-squares trend of the balance over 6 months, as % of the average balance per month
           REGR_SLOPE(end_balance, -months_ago) FILTER (WHERE months_ago <= 6)
             / NULLIF(AVG(end_balance) FILTER (WHERE months_ago <= 6), 0)                       AS balance_slope_6m,
           -- income stability: coefficient of variation of monthly credits
           STDDEV_SAMP(credits) FILTER (WHERE months_ago <= 6)
             / NULLIF(AVG(credits) FILTER (WHERE months_ago <= 6), 0)                           AS credit_cv_6m,
           COUNT(*) FILTER (WHERE months_ago <= 6 AND debits > credits)                         AS months_net_outflow_6m
    FROM history
    GROUP BY customer_id
),
rfm AS (   -- quintiles, 5 = best. customer_id breaks ties so results are deterministic
    SELECT customer_id,
           6 - NTILE(5) OVER (ORDER BY last_txn_days, customer_id) AS r,
           NTILE(5) OVER (ORDER BY txn_count_90d, customer_id)     AS f,
           NTILE(5) OVER (ORDER BY avg_balance, customer_id)       AS m
    FROM {schema}.customers
)
SELECT c.customer_id,
       r.r AS "R", r.f AS "F", r.m AS "M",
       r.r::text || r.f::text || r.m::text      AS "RFM",
       b.balance_ratio_3v3, b.balance_slope_6m, b.credit_cv_6m, b.months_net_outflow_6m
FROM {schema}.customers c
JOIN rfm r USING (customer_id)
LEFT JOIN behaviour b USING (customer_id);

ALTER TABLE {schema}.customer_features ADD PRIMARY KEY (customer_id);
