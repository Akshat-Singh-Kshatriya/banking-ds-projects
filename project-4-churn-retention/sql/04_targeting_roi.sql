-- =====================================================================
-- 03_targeting_roi.sql  |  Cumulative retention economics by targeting
--                          depth, ranking customers by expected value
--                          (not by risk alone).
-- Input : scored (best_ev_idr, offer_cost_idr, saved_value_idr per customer)
-- =====================================================================
WITH ranked AS (
    SELECT *,
           NTILE(10) OVER (ORDER BY best_ev_idr DESC) AS value_decile
    FROM scored
),
by_decile AS (
    SELECT
        value_decile,
        COUNT(*)                  AS customers,
        AVG(p_attrition)          AS avg_risk,
        SUM(saved_value_idr)      AS saved_value_idr,
        SUM(offer_cost_idr)       AS offer_cost_idr,
        SUM(best_ev_idr)          AS net_value_idr
    FROM ranked
    GROUP BY value_decile
)
SELECT
    *,
    SUM(customers)       OVER (ORDER BY value_decile) AS cum_customers_targeted,
    SUM(offer_cost_idr)  OVER (ORDER BY value_decile) AS cum_cost_idr,
    SUM(net_value_idr)   OVER (ORDER BY value_decile) AS cum_net_value_idr,
    SUM(saved_value_idr) OVER (ORDER BY value_decile) * 1.0
        / NULLIF(SUM(offer_cost_idr) OVER (ORDER BY value_decile), 0)
                                                     AS cum_roi_multiple
FROM by_decile
ORDER BY value_decile;
