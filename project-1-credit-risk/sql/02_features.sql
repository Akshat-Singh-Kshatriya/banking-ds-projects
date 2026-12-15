-- Model-ready feature table: one row per applicant.
-- Everything is computed from data available AT application time (no look-ahead).
-- The PySpark job in credit/spark_features.py computes exactly the same columns;
-- tests/test_parity.py checks both agree.
SET search_path TO credit;
DROP TABLE IF EXISTS applicant_features;

CREATE TABLE applicant_features AS
WITH acct AS (                      -- current credit exposure
    SELECT applicant_id,
           COUNT(*)                                                                      AS n_accounts,
           COUNT(*) FILTER (WHERE is_active)                                             AS n_active_accounts,
           MAX(months_since_open)                                                        AS credit_vintage_months,
           SUM(current_balance) FILTER (WHERE is_active)                                 AS total_outstanding,
           SUM(emi)             FILTER (WHERE is_active)                                 AS existing_emi,
           SUM(current_balance)   FILTER (WHERE is_active AND account_type = 'Credit card') AS cc_balance,
           SUM(sanctioned_amount) FILTER (WHERE is_active AND account_type = 'Credit card') AS cc_limit,
           COUNT(*) FILTER (WHERE is_active AND account_type IN ('Personal loan', 'Consumer durable'))
                                                                                         AS n_unsecured_active
    FROM bureau_accounts
    GROUP BY applicant_id
),
delinquency AS (                    -- repayment track record
    SELECT applicant_id,
           MAX(dpd) FILTER (WHERE months_before_app <= 6)                    AS max_dpd_6m,
           MAX(dpd) FILTER (WHERE months_before_app <= 12)                   AS max_dpd_12m,
           MAX(dpd)                                                          AS max_dpd_24m,
           COUNT(*) FILTER (WHERE dpd >= 30 AND months_before_app <= 12)     AS n_30plus_12m,
           MIN(months_before_app) FILTER (WHERE dpd > 0)                     AS months_since_last_delinq,
           SUM(balance) FILTER (WHERE months_before_app = 1)
             / NULLIF(SUM(balance) FILTER (WHERE months_before_app = 7), 0)  AS balance_growth_6m
    FROM bureau_monthly
    GROUP BY applicant_id
),
roll_forward AS (                   -- months where an account slipped into a WORSE DPD bucket
    SELECT applicant_id,
           COUNT(*) FILTER (WHERE dpd > prev_dpd AND months_before_app <= 12) AS n_roll_forward_12m
    FROM (
        SELECT applicant_id, months_before_app, dpd,
               LAG(dpd) OVER (PARTITION BY account_id ORDER BY months_before_app DESC) AS prev_dpd
        FROM bureau_monthly
    ) m
    GROUP BY applicant_id
),
enquiries AS (                      -- credit hunger
    SELECT applicant_id,
           COUNT(*) FILTER (WHERE days_before_app <= 90)  AS enquiries_3m,
           COUNT(*) FILTER (WHERE days_before_app <= 180) AS enquiries_6m
    FROM bureau_enquiries
    GROUP BY applicant_id
)
SELECT a.applicant_id,
       a.application_date,
       a.age, a.employment_type, a.employment_years, a.monthly_income, a.residence_type, a.dependents,
       a.city_tier, a.existing_customer::int                                    AS existing_customer,
       a.loan_purpose, a.loan_amount, a.tenure_months, a.interest_rate,
       a.loan_amount / a.monthly_income                                         AS loan_to_income,
       (COALESCE(ac.existing_emi, 0) + a.new_emi) / a.monthly_income            AS foir,  -- fixed obligations to income
       COALESCE(ac.n_accounts, 0)                                               AS n_accounts,
       COALESCE(ac.n_active_accounts, 0)                                        AS n_active_accounts,
       COALESCE(ac.n_unsecured_active, 0)                                       AS n_unsecured_active,
       ac.credit_vintage_months,                                                -- NULL = new to credit
       COALESCE(ac.total_outstanding, 0) / a.monthly_income                     AS outstanding_to_income,
       ac.cc_balance / NULLIF(ac.cc_limit, 0)                                   AS cc_utilization,  -- NULL = no card
       COALESCE(d.max_dpd_6m, 0)                                                AS max_dpd_6m,
       COALESCE(d.max_dpd_12m, 0)                                               AS max_dpd_12m,
       COALESCE(d.max_dpd_24m, 0)                                               AS max_dpd_24m,
       COALESCE(d.n_30plus_12m, 0)                                              AS n_30plus_12m,
       d.months_since_last_delinq,                                              -- NULL = never delinquent
       d.balance_growth_6m,
       COALESCE(r.n_roll_forward_12m, 0)                                        AS n_roll_forward_12m,
       COALESCE(e.enquiries_3m, 0)                                              AS enquiries_3m,
       COALESCE(e.enquiries_6m, 0)                                              AS enquiries_6m,
       (ac.applicant_id IS NULL)::int                                           AS thin_file,
       o.default_12m
FROM applicants a
LEFT JOIN acct         ac USING (applicant_id)
LEFT JOIN delinquency  d  USING (applicant_id)
LEFT JOIN roll_forward r  USING (applicant_id)
LEFT JOIN enquiries    e  USING (applicant_id)
JOIN loan_outcomes     o  USING (applicant_id);

ALTER TABLE applicant_features ADD PRIMARY KEY (applicant_id);
CREATE INDEX ON applicant_features (application_date);
