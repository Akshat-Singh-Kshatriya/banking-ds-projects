-- =====================================================================
-- 02_gains_table.sql  |  Decile gains / lift table on out-of-fold scores
-- Input : scored (one row per renewal-due customer, p_attrition from CV)
-- =====================================================================
WITH ranked AS (
    SELECT *,
           NTILE(10) OVER (ORDER BY p_attrition DESC) AS risk_decile
    FROM scored
),
by_decile AS (
    SELECT
        risk_decile,
        COUNT(*)                     AS customers,
        SUM(attrited)                AS attriters,
        AVG(attrited)                AS attrition_rate,
        MIN(p_attrition)             AS min_score,
        MAX(p_attrition)             AS max_score,
        SUM(value_at_risk_idr)       AS value_at_risk_idr
    FROM ranked
    GROUP BY risk_decile
)
SELECT
    *,
    SUM(attriters) OVER (ORDER BY risk_decile) * 1.0
        / SUM(attriters) OVER ()                          AS cum_capture,
    attrition_rate / (SUM(attriters) OVER () * 1.0
        / SUM(customers) OVER ())                         AS lift,
    SUM(value_at_risk_idr) OVER (ORDER BY risk_decile) * 1.0
        / SUM(value_at_risk_idr) OVER ()                  AS cum_value_capture
FROM by_decile
ORDER BY risk_decile;
