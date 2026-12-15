-- Portfolio analytics a credit-risk analyst runs every month.
-- Each query is named with "-- name:" so credit/sql_reports.py and the dashboard can run them one by one.

-- name: vintage_default_rate
-- Default rate by application month (cohort/vintage view) with a 3-month moving average
WITH monthly AS (
    SELECT DATE_TRUNC('month', a.application_date)::date AS vintage,
           COUNT(*)                                     AS loans,
           AVG(o.default_12m)                           AS default_rate
    FROM credit.applicants a
    JOIN credit.loan_outcomes o USING (applicant_id)
    GROUP BY 1
)
SELECT vintage, loans,
       ROUND(default_rate * 100, 2)                                                           AS default_rate_pct,
       ROUND(AVG(default_rate) OVER (ORDER BY vintage ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) * 100, 2)
                                                                                              AS default_rate_3m_avg_pct
FROM monthly
ORDER BY vintage;

-- name: risk_by_employment_and_foir
-- Default rate by employment type x FOIR band, with sub-totals (ROLLUP)
SELECT COALESCE(employment_type, 'ALL')                                AS employment_type,
       COALESCE(foir_band, 'ALL')                                      AS foir_band,
       COUNT(*)                                                        AS loans,
       ROUND(AVG(default_12m) * 100, 2)                                AS default_rate_pct
FROM (
    SELECT employment_type, default_12m,
           CASE WHEN foir < 0.4 THEN '1. <40%' WHEN foir < 0.55 THEN '2. 40-55%'
                WHEN foir < 0.7 THEN '3. 55-70%' ELSE '4. 70%+' END    AS foir_band
    FROM credit.applicant_features
) t
GROUP BY ROLLUP (employment_type, foir_band)
ORDER BY 1, 2;

-- name: roll_rate_matrix
-- Bureau roll rates: % of accounts moving from one DPD bucket to another the following month
WITH buckets AS (
    SELECT account_id, months_before_app,
           CASE WHEN dpd = 0 THEN '0 current' WHEN dpd < 30 THEN '1-29' WHEN dpd < 60 THEN '30-59'
                WHEN dpd < 90 THEN '60-89' ELSE '90+' END                                   AS bucket
    FROM credit.bureau_monthly
),
transitions AS (
    SELECT bucket AS from_bucket,
           LEAD(bucket) OVER (PARTITION BY account_id ORDER BY months_before_app DESC)       AS to_bucket
    FROM buckets
)
SELECT from_bucket, to_bucket, COUNT(*) AS accounts,
       ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (PARTITION BY from_bucket), 2)        AS pct_of_from_bucket
FROM transitions
WHERE to_bucket IS NOT NULL
GROUP BY from_bucket, to_bucket
ORDER BY from_bucket, to_bucket;

-- name: enquiry_intensity
-- "Credit hungry" signal: default rate rises with recent enquiries
SELECT LEAST(enquiries_6m, 4)                            AS enquiries_6m_capped,
       COUNT(*)                                          AS loans,
       ROUND(AVG(default_12m) * 100, 2)                  AS default_rate_pct,
       ROUND(AVG(default_12m) / (SELECT AVG(default_12m) FROM credit.applicant_features), 2) AS risk_index
FROM credit.applicant_features
GROUP BY 1
ORDER BY 1;

-- name: exposure_concentration
-- How concentrated is the book? Share of disbursed amount held by the largest borrowers
WITH ranked AS (
    SELECT loan_amount, NTILE(10) OVER (ORDER BY loan_amount DESC) AS decile
    FROM credit.applicants
)
SELECT decile,
       COUNT(*)                                                         AS loans,
       ROUND((SUM(loan_amount) / 1e7)::numeric, 2)                                 AS amount_cr,
       ROUND((100 * SUM(SUM(loan_amount)) OVER (ORDER BY decile) / SUM(SUM(loan_amount)) OVER ())::numeric, 1)
                                                                        AS cumulative_share_pct
FROM ranked
GROUP BY decile
ORDER BY decile;

-- name: thin_file_vs_bureau
-- New-to-credit applicants vs those with bureau history
SELECT CASE WHEN thin_file = 1 THEN 'New to credit' ELSE 'Has bureau history' END AS segment,
       COUNT(*)                                     AS loans,
       ROUND(AVG(default_12m) * 100, 2)             AS default_rate_pct,
       ROUND(AVG(monthly_income))                   AS avg_income,
       ROUND(PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY loan_amount)) AS median_loan
FROM credit.applicant_features
GROUP BY 1;
