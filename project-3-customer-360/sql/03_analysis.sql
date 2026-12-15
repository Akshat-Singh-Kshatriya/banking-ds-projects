-- Business questions a retail-banking analytics team answers in SQL. Named with "-- name:".

-- name: cross_sell_penetration
-- Product penetration by occupation: where is the white space?
SELECT occupation,
       COUNT(*)                                               AS customers,
       ROUND(100.0 * AVG(has_fd::int), 1)                     AS fd_pct,
       ROUND(100.0 * AVG(has_credit_card::int), 1)            AS credit_card_pct,
       ROUND(100.0 * AVG(has_personal_loan::int), 1)          AS personal_loan_pct,
       ROUND(100.0 * AVG(has_mutual_fund::int), 1)            AS mutual_fund_pct,
       ROUND(AVG(n_products), 2)                              AS products_per_customer
FROM {schema}.customers
GROUP BY ROLLUP (occupation)
ORDER BY products_per_customer DESC;

-- name: product_pair_affinity
-- Which products are held together? (self-join on product flags, lift vs independence)
WITH holdings AS (
    SELECT customer_id, p.product
    FROM {schema}.customers c
    CROSS JOIN LATERAL (VALUES ('FD', c.has_fd), ('Credit card', c.has_credit_card),
                               ('Personal loan', c.has_personal_loan), ('Home loan', c.has_home_loan),
                               ('Mutual fund', c.has_mutual_fund), ('Insurance', c.has_insurance)) AS p(product, held)
    WHERE p.held
),
n AS (SELECT COUNT(*)::float8 AS total FROM {schema}.customers),
single AS (SELECT product, COUNT(*) / (SELECT total FROM n) AS support FROM holdings GROUP BY product)
SELECT a.product AS product_a, b.product AS product_b,
       COUNT(*)                                                               AS customers_with_both,
       ROUND((COUNT(*) / (SELECT total FROM n) / (sa.support * sb.support))::numeric, 2) AS lift
FROM holdings a
JOIN holdings b ON a.customer_id = b.customer_id AND a.product < b.product
JOIN single sa ON sa.product = a.product
JOIN single sb ON sb.product = b.product
GROUP BY a.product, b.product, sa.support, sb.support
ORDER BY lift DESC;

-- name: branch_league_table
-- Branch ranking on book quality: balances, engagement and churn risk signals
SELECT branch,
       COUNT(*)                                                    AS customers,
       ROUND(SUM(avg_balance)::numeric / 1e7, 2)                   AS balances_cr,
       ROUND(AVG(n_products), 2)                                   AS products_per_customer,
       ROUND(100.0 * AVG((balance_trend_3m < 0.8)::int), 1)        AS pct_balance_falling,
       RANK() OVER (ORDER BY SUM(avg_balance) DESC)                AS rank_by_balances,
       RANK() OVER (ORDER BY AVG(n_products) DESC)                 AS rank_by_cross_sell
FROM {schema}.customers
GROUP BY branch
ORDER BY rank_by_balances;

-- name: rfm_segments
-- RFM segment sizes, value and actual next-quarter churn
SELECT CASE WHEN f."R" >= 4 AND f."F" >= 4 AND f."M" >= 4 THEN '1. Champions'
            WHEN f."R" >= 4 AND f."F" >= 3                 THEN '2. Loyal / active'
            WHEN f."R" <= 2 AND f."M" >= 4                 THEN '3. High value, going quiet'
            WHEN f."R" <= 2 AND f."F" <= 2                 THEN '4. Dormant'
            ELSE '5. Others' END                           AS rfm_segment,
       COUNT(*)                                            AS customers,
       ROUND(SUM(c.avg_balance)::numeric / 1e7, 2)         AS balances_cr,
       ROUND(100.0 * AVG(c.y_churn::int), 1)               AS churn_next_qtr_pct
FROM {schema}.customers c
JOIN {schema}.customer_features f USING (customer_id)
GROUP BY 1
ORDER BY 1;

-- name: salary_account_gap
-- Salaried customers whose salary is NOT credited here: the biggest acquisition lever
SELECT city_tier,
       COUNT(*) FILTER (WHERE occupation = 'Salaried')                                   AS salaried,
       COUNT(*) FILTER (WHERE occupation = 'Salaried' AND NOT salary_credit)             AS salary_elsewhere,
       ROUND(100.0 * COUNT(*) FILTER (WHERE occupation = 'Salaried' AND NOT salary_credit)
             / NULLIF(COUNT(*) FILTER (WHERE occupation = 'Salaried'), 0), 1)            AS gap_pct
FROM {schema}.customers
GROUP BY city_tier
ORDER BY gap_pct DESC;
