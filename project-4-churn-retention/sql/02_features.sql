-- =====================================================================
-- 02_features.sql  |  Renewal-due population + leakage-safe features
-- Engine: DuckDB; written in portable SQL (CTEs, CASE, LN, FLOOR,
--         MAKE_DATE) that also runs on PostgreSQL.
-- Input : raw_customers  (Churn_XYZ_v1.0.csv, one row per customer)
-- Output: features
--
--   * attrited = 1 - Churn   (source label is inverted, see 01_label_audit)
--   * Dates are YYMM integers (e.g. 1611 = Nov-2016).
--   * Observation point  : Dec-2023 (features use data up to here)
--   * Performance window : Jan-2024 .. Aug-2025 (outcome observed here)
--   * Leaky columns never selected: LastDteOpen, LastExpDate (as a feature),
--     TotalActiveCard, CustVisaCard, CustMastercardCard (counts rise on
--     renewal), Trx2024, Trx2025, LastTrxDate, MonthsSinceLastTrx,
--     TotalBillingAmount, UsagePercent, TotalActiveMonths, AvgTrxPerMonth.
-- =====================================================================

DROP TABLE IF EXISTS features;

CREATE TABLE features AS
WITH base AS (
    SELECT
        CIF                                           AS customer_id,
        1 - Churn                                     AS attrited,
        COALESCE(CustSex, 'Unknown')                  AS gender,
        COALESCE(CustMaritalStatus, 'Unknown')        AS marital_status,
        Age                                           AS age,
        CustLimit                                     AS credit_limit,
        FirstDteOpen, FirstExpDate, LastExpDate,
        Trx2022                                       AS trx_2022,
        Trx2023                                       AS trx_2023,
        AvgBillingAmount                              AS avg_ticket_size
    FROM raw_customers
),
renewal_due AS (
    -- On book at Dec-2023 and a card came up for renewal in the
    -- performance window: the only customers who could lapse.
    SELECT
        *,
        CASE WHEN LastExpDate BETWEEN 2401 AND 2508 THEN LastExpDate
             ELSE FirstExpDate END                    AS renewal_due_yymm
    FROM base
    WHERE FirstDteOpen <= 2312
      AND (   FirstExpDate BETWEEN 2401 AND 2508
           OR LastExpDate  BETWEEN 2401 AND 2508)
)
SELECT
    customer_id,
    attrited,
    gender,
    marital_status,
    age,
    credit_limit,
    LN(credit_limit)                                  AS log_credit_limit,
    (2023 - (2000 + FLOOR(FirstDteOpen / 100))) * 12
        + (12 - FirstDteOpen % 100)                   AS tenure_months,
    trx_2022,
    trx_2023,
    (trx_2023 - trx_2022) * 1.0 / (trx_2022 + 1)      AS trx_change_pct,
    CASE WHEN trx_2023 < 12                    THEN 'Dormant'
         WHEN (trx_2023 - trx_2022) * 1.0 / (trx_2022 + 1) < -0.2
                                               THEN 'Declining'
         ELSE 'Stable' END                            AS engagement_segment,
    -- valuation-only fields (NOT model features)
    avg_ticket_size,
    (trx_2022 + trx_2023) / 2.0 * avg_ticket_size     AS est_annual_spend,
    MAKE_DATE(CAST(2000 + FLOOR(renewal_due_yymm / 100) AS INTEGER),
              CAST(renewal_due_yymm % 100 AS INTEGER), 1)
                                                      AS renewal_due_date
FROM renewal_due;
