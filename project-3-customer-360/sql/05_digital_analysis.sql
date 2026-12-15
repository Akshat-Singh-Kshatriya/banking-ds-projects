-- Digital channel analytics: funnel, drop-off diagnosis, adoption, cohort retention, A/B readout.
-- Named with "-- name:". {schema} is replaced at run time.

-- name: loan_funnel
-- Digital personal-loan funnel: how many journeys reach each step, step-to-step and overall conversion.
WITH reached AS (
    SELECT step_no, step, COUNT(*) AS journeys
    FROM {schema}.loan_journey_events
    GROUP BY step_no, step
)
SELECT step_no, step, journeys,
       ROUND(100.0 * journeys / LAG(journeys) OVER (ORDER BY step_no), 1)          AS step_conversion_pct,
       ROUND(100.0 * journeys / FIRST_VALUE(journeys) OVER (ORDER BY step_no), 1)  AS overall_pct,
       LAG(journeys) OVER (ORDER BY step_no) - journeys                            AS dropped_here
FROM reached
ORDER BY step_no;

-- name: biggest_leak_value
-- Where is the most money lost? ₹ of requested loans abandoned at each step (the step they failed to complete).
WITH last_step AS (
    SELECT j.journey_id, j.requested_amount, MAX(e.step_no) AS last_step
    FROM {schema}.loan_journeys j
    JOIN {schema}.loan_journey_events e USING (journey_id)
    GROUP BY j.journey_id, j.requested_amount
),
steps AS (SELECT DISTINCT step_no, step FROM {schema}.loan_journey_events)
SELECT s.step                                       AS lost_at_step,
       COUNT(*)                                     AS journeys_lost,
       ROUND((SUM(l.requested_amount) / 1e7)::numeric, 2) AS requested_cr_lost,
       ROUND((100.0 * SUM(l.requested_amount) / SUM(SUM(l.requested_amount)) OVER ())::numeric, 1) AS share_of_loss_pct
FROM last_step l
JOIN steps s ON s.step_no = l.last_step + 1
WHERE l.last_step < 6
GROUP BY s.step_no, s.step
ORDER BY requested_cr_lost DESC;

-- name: kyc_dropoff_by_segment
-- Diagnose the KYC step: conversion from eligibility check to KYC complete, by device x city tier.
WITH j AS (
    SELECT lj.journey_id, lj.device, c.city_tier,
           BOOL_OR(e.step_no = 2) AS reached_eligibility,
           BOOL_OR(e.step_no = 3) AS completed_kyc
    FROM {schema}.loan_journeys lj
    JOIN {schema}.customers c USING (customer_id)
    JOIN {schema}.loan_journey_events e USING (journey_id)
    GROUP BY lj.journey_id, lj.device, c.city_tier
)
SELECT device, city_tier,
       COUNT(*) FILTER (WHERE reached_eligibility)                                   AS at_kyc_step,
       ROUND(100.0 * COUNT(*) FILTER (WHERE completed_kyc)
             / NULLIF(COUNT(*) FILTER (WHERE reached_eligibility), 0), 1)            AS kyc_pass_pct
FROM j
GROUP BY device, city_tier
HAVING COUNT(*) FILTER (WHERE reached_eligibility) >= 30
ORDER BY kyc_pass_pct;

-- name: esign_trend_by_device
-- Monthly e-sign success by device: spots a broken app release that the overall average hides.
WITH j AS (
    SELECT lj.journey_id, lj.device, TO_CHAR(lj.started_at, 'YYYY-MM') AS month,
           BOOL_OR(e.step_no = 4) AS accepted, BOOL_OR(e.step_no = 5) AS signed
    FROM {schema}.loan_journeys lj
    JOIN {schema}.loan_journey_events e USING (journey_id)
    GROUP BY lj.journey_id, lj.device, month
)
SELECT month, device,
       COUNT(*) FILTER (WHERE accepted)                                              AS accepted,
       ROUND(100.0 * COUNT(*) FILTER (WHERE signed) / NULLIF(COUNT(*) FILTER (WHERE accepted), 0), 1) AS esign_pct
FROM j
GROUP BY month, device
ORDER BY month, device;

-- name: funnel_by_source
-- Which acquisition channel brings journeys that actually disburse?
SELECT lj.source,
       COUNT(DISTINCT lj.journey_id)                                                 AS journeys,
       COUNT(*) FILTER (WHERE e.step_no = 6)                                         AS disbursed,
       ROUND(100.0 * COUNT(*) FILTER (WHERE e.step_no = 6) / COUNT(DISTINCT lj.journey_id), 1) AS conversion_pct,
       ROUND((SUM(lj.requested_amount) FILTER (WHERE e.step_no = 6) / 1e7)::numeric, 2) AS disbursed_cr
FROM {schema}.loan_journeys lj
JOIN {schema}.loan_journey_events e USING (journey_id)
GROUP BY lj.source
ORDER BY conversion_pct DESC;

-- name: time_to_disburse
-- Speed of the digital journey: median and 90th-percentile minutes from offer to disbursal, by device.
WITH t AS (
    SELECT lj.device,
           EXTRACT(EPOCH FROM MAX(e.event_ts) - MIN(e.event_ts)) / 60 AS minutes
    FROM {schema}.loan_journeys lj
    JOIN {schema}.loan_journey_events e USING (journey_id)
    GROUP BY lj.journey_id, lj.device
    HAVING MAX(e.step_no) = 6
)
SELECT device, COUNT(*) AS disbursed,
       ROUND(PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY minutes)::numeric, 0) AS median_minutes,
       ROUND(PERCENTILE_CONT(0.9) WITHIN GROUP (ORDER BY minutes)::numeric, 0) AS p90_minutes
FROM t
GROUP BY device
ORDER BY median_minutes;

-- name: monthly_active_users
-- App adoption: registered users, monthly active users (MAU), activation rate and sessions per active user.
WITH months AS (SELECT DISTINCT month FROM {schema}.monthly_history),
reg AS (
    SELECT m.month, COUNT(u.customer_id) AS registered_to_date
    FROM months m
    LEFT JOIN {schema}.app_users u ON u.registered AND u.registered_month <= m.month
    GROUP BY m.month
),
act AS (
    SELECT month, COUNT(*) AS mau, SUM(sessions) AS sessions
    FROM {schema}.app_monthly GROUP BY month
)
SELECT r.month, r.registered_to_date, COALESCE(a.mau, 0) AS mau,
       ROUND(100.0 * a.mau / NULLIF(r.registered_to_date, 0), 1)                     AS active_pct,
       ROUND(a.sessions::numeric / NULLIF(a.mau, 0), 1)                              AS sessions_per_user,
       ROUND(100.0 * (a.mau - LAG(a.mau) OVER (ORDER BY r.month)) / NULLIF(LAG(a.mau) OVER (ORDER BY r.month), 0), 1)
                                                                                     AS mau_growth_pct
FROM reg r LEFT JOIN act a USING (month)
ORDER BY r.month;

-- name: cohort_retention
-- Monthly cohort retention: % of each registration cohort still active k months later.
WITH idx AS (
    SELECT month, ROW_NUMBER() OVER (ORDER BY month) AS m
    FROM (SELECT DISTINCT month FROM {schema}.monthly_history) x
),
activity AS (
    SELECT u.registered_month AS cohort, a.customer_id, ia.m - ic.m AS months_since
    FROM {schema}.app_monthly a
    JOIN {schema}.app_users u USING (customer_id)
    JOIN idx ia ON ia.month = a.month
    JOIN idx ic ON ic.month = u.registered_month
),
sizes AS (SELECT cohort, COUNT(DISTINCT customer_id) AS cohort_size FROM activity WHERE months_since = 0 GROUP BY cohort),
age AS (   -- how many months of follow-up each cohort has; younger cohorts get NULL, not a fake 0%
    SELECT ic.month AS cohort, (SELECT MAX(m) FROM idx) - ic.m AS months_observed FROM idx ic
)
SELECT a.cohort, s.cohort_size,
       CASE WHEN g.months_observed >= 1 THEN ROUND(100.0 * COUNT(DISTINCT customer_id) FILTER (WHERE months_since = 1) / s.cohort_size, 1) END AS m1_pct,
       CASE WHEN g.months_observed >= 2 THEN ROUND(100.0 * COUNT(DISTINCT customer_id) FILTER (WHERE months_since = 2) / s.cohort_size, 1) END AS m2_pct,
       CASE WHEN g.months_observed >= 3 THEN ROUND(100.0 * COUNT(DISTINCT customer_id) FILTER (WHERE months_since = 3) / s.cohort_size, 1) END AS m3_pct,
       CASE WHEN g.months_observed >= 6 THEN ROUND(100.0 * COUNT(DISTINCT customer_id) FILTER (WHERE months_since = 6) / s.cohort_size, 1) END AS m6_pct
FROM activity a JOIN sizes s USING (cohort) JOIN age g USING (cohort)
GROUP BY a.cohort, s.cohort_size, g.months_observed
ORDER BY a.cohort;

-- name: digital_adoption_by_segment
-- Who is still not on the app? Registration and activity by age band and city tier (+ all-ages subtotal).
WITH base AS (
    SELECT CASE WHEN c.age < 30 THEN '21-29' WHEN c.age < 45 THEN '30-44' WHEN c.age < 60 THEN '45-59' ELSE '60+' END AS age_band,
           c.city_tier, u.registered,
           EXISTS (SELECT 1 FROM {schema}.app_monthly a
                   WHERE a.customer_id = c.customer_id
                     AND a.month = (SELECT MAX(month) FROM {schema}.monthly_history)) AS active_last_month
    FROM {schema}.customers c
    JOIN {schema}.app_users u USING (customer_id)
)
SELECT COALESCE(age_band, 'All ages')                       AS age_band, city_tier,
       COUNT(*)                                             AS customers,
       ROUND(100.0 * AVG(registered::int), 1)               AS registered_pct,
       ROUND(100.0 * AVG(active_last_month::int), 1)        AS active_last_month_pct
FROM base
GROUP BY ROLLUP (age_band), city_tier
ORDER BY age_band = 'All ages' OR age_band IS NULL, age_band, city_tier;

-- name: digital_migration_targets
-- Branch-dependent customers most worth moving to the app: active, valuable, not registered.
SELECT c.customer_code, c.branch, c.rm_id, c.age, c.city_tier,
       ROUND(c.avg_balance::numeric, 0) AS avg_balance, c.txn_count_90d, c.upi_txn_30d,
       NTILE(10) OVER (ORDER BY c.avg_balance + 500 * c.txn_count_90d DESC) AS value_decile
FROM {schema}.customers c
JOIN {schema}.app_users u USING (customer_id)
WHERE NOT u.registered AND NOT c.do_not_contact AND c.age < 60
ORDER BY c.avg_balance + 500 * c.txn_count_90d DESC
LIMIT 25;

-- name: ab_test_readout
-- A/B test summary straight from SQL: conversion per variant (significance is computed in Python).
SELECT variant, COUNT(*) AS users,
       ROUND(100.0 * AVG(clicked::int), 2)     AS click_pct,
       ROUND(100.0 * AVG(disbursed::int), 2)   AS disbursal_pct,
       ROUND(100.0 * AVG(complained::int), 3)  AS complaint_pct,
       ROUND((SUM(loan_amount) / 1e7)::numeric, 2) AS disbursed_cr
FROM {schema}.experiment_users
GROUP BY variant
ORDER BY variant;
