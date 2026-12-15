-- =====================================================================
-- 01_label_audit.sql  |  What does the source `Churn` label really mean?
-- Input : raw_customers (Churn_XYZ_v1.0.csv as published on Zenodo)
--
-- Finding: Churn = 1 customers hold valid cards and still transact in
-- 2025; Churn = 0 customers have every card expired by Aug-2025.
-- So the label is inverted (1 = retained) and is an exact function of
-- card expiry. See README "Data audit".
-- =====================================================================
SELECT
    CASE WHEN LastExpDate <= 2508 THEN 'All cards expired by Aug-2025'
         ELSE 'Card valid after Aug-2025' END        AS card_status,
    Churn                                            AS source_churn_label,
    COUNT(*)                                         AS customers,
    ROUND(AVG(Trx2025), 1)                           AS avg_trx_2025,
    ROUND(AVG(TotalActiveCard), 2)                   AS avg_active_cards,
    ROUND(AVG(MonthsSinceLastTrx), 1)                AS avg_months_since_last_trx
FROM raw_customers
GROUP BY 1, 2
ORDER BY 1, 2;
