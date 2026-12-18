-- name: q01_filter
SELECT
    subscriber_id,
    name,
    city,
    monthly_charges_inr
FROM subscribers
WHERE city IN ('Delhi', 'Pune')
  AND monthly_charges_inr BETWEEN 600 AND 900
  AND name LIKE 'A%'
ORDER BY monthly_charges_inr DESC, subscriber_id ASC
LIMIT 10 OFFSET 5;

-- name: q02_plan_summary
SELECT
    p.plan_id,
    COUNT(s.subscriber_id) AS subscribers,
    ROUND(AVG(s.monthly_charges_inr), 2) AS avg_charges_inr,
    ROUND(100.0 * SUM(s.churned) / COUNT(s.subscriber_id), 2) AS churn_rate_pct
FROM plans p
INNER JOIN subscribers s ON p.plan_id = s.plan_id
GROUP BY p.plan_id
ORDER BY p.plan_id ASC;

-- name: q03_plan_leftjoin
SELECT
    p.plan_id,
    p.plan_name,
    COUNT(s.subscriber_id) AS subscribers
FROM plans p
LEFT JOIN subscribers s ON p.plan_id = s.plan_id
GROUP BY p.plan_id, p.plan_name
ORDER BY p.plan_id ASC;

-- name: q04_idle_agents
SELECT
    a.agent_id,
    a.agent_name
FROM agents a
LEFT JOIN tickets t ON a.agent_id = t.agent_id
WHERE t.ticket_id IS NULL
ORDER BY a.agent_id ASC;

-- name: q05_set_operations
WITH billing_subs AS (
    SELECT DISTINCT subscriber_id
    FROM tickets
    WHERE category = 'billing'
),
router_subs AS (
    SELECT DISTINCT subscriber_id
    FROM tickets
    WHERE category = 'router'
),
union_all_rows AS (
    SELECT subscriber_id FROM billing_subs
    UNION ALL
    SELECT subscriber_id FROM router_subs
),
union_rows AS (
    SELECT subscriber_id FROM billing_subs
    UNION
    SELECT subscriber_id FROM router_subs
),
intersect_rows AS (
    SELECT subscriber_id FROM billing_subs
    INTERSECT
    SELECT subscriber_id FROM router_subs
),
billing_only_rows AS (
    SELECT subscriber_id FROM billing_subs
    EXCEPT
    SELECT subscriber_id FROM router_subs
)
SELECT
    (SELECT COUNT(*) FROM union_all_rows) AS n_union_all,
    (SELECT COUNT(*) FROM union_rows) AS n_union,
    (SELECT COUNT(*) FROM intersect_rows) AS n_intersect,
    (SELECT COUNT(*) FROM billing_only_rows) AS n_billing_only;

-- name: q06_slow_billing_subscribers
WITH billing_closed AS (
    SELECT subscriber_id, resolution_hours
    FROM tickets
    WHERE category = 'billing'
      AND resolution_hours IS NOT NULL
),
overall_avg AS (
    SELECT AVG(resolution_hours) AS avg_all
    FROM billing_closed
),
per_sub AS (
    SELECT
        subscriber_id,
        COUNT(*) AS n_tickets,
        ROUND(AVG(resolution_hours), 2) AS avg_hours
    FROM billing_closed
    GROUP BY subscriber_id
)
SELECT
    subscriber_id,
    n_tickets,
    avg_hours
FROM per_sub
WHERE avg_hours > (SELECT avg_all FROM overall_avg)
ORDER BY avg_hours DESC, subscriber_id ASC
LIMIT 5;

-- name: q07_top_per_city
WITH ranked AS (
    SELECT
        city,
        subscriber_id,
        monthly_charges_inr,
        ROW_NUMBER() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC, subscriber_id ASC
        ) AS row_num,
        RANK() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC
        ) AS rnk,
        DENSE_RANK() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC
        ) AS dense_rnk,
        ROUND(
            AVG(monthly_charges_inr) OVER (PARTITION BY city),
            2
        ) AS city_avg_charges_inr
    FROM subscribers
)
SELECT
    city,
    subscriber_id,
    monthly_charges_inr,
    row_num,
    rnk,
    dense_rnk,
    city_avg_charges_inr
FROM ranked
WHERE row_num <= 3
ORDER BY city ASC, row_num ASC, subscriber_id ASC;

-- name: q08_usage_trend
WITH monthly_pivoted AS (
    SELECT
        subscriber_id,
        MAX(CASE WHEN month = '2026-09' THEN data_gb END) AS usage_sep_gb,
        MAX(CASE WHEN month = '2026-10' THEN data_gb END) AS usage_oct_gb
    FROM monthly_usage
    GROUP BY subscriber_id
),
rolling_3m AS (
    SELECT
        subscriber_id,
        month,
        data_gb,
        AVG(data_gb) OVER (
            PARTITION BY subscriber_id
            ORDER BY month ASC
            ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
        ) AS rolling_avg_gb
    FROM monthly_usage
),
oct_rolling AS (
    SELECT
        subscriber_id,
        ROUND(rolling_avg_gb, 2) AS usage_3m_avg_gb
    FROM rolling_3m
    WHERE month = '2026-10'
)
SELECT
    p.subscriber_id,
    p.usage_oct_gb,
    p.usage_sep_gb,
    ROUND(
        CASE
            WHEN p.usage_sep_gb IS NULL OR p.usage_sep_gb = 0 THEN NULL
            ELSE ((p.usage_oct_gb - p.usage_sep_gb) * 100.0) / p.usage_sep_gb
        END,
        2
    ) AS usage_change_pct,
    r.usage_3m_avg_gb
FROM monthly_pivoted p
LEFT JOIN oct_rolling r ON p.subscriber_id = r.subscriber_id
ORDER BY p.subscriber_id ASC;

-- name: q09_features
WITH ticket_agg AS (
    SELECT
        subscriber_id,
        COUNT(*) AS tickets_90d,
        ROUND(AVG(resolution_hours), 2) AS avg_resolution_hours
    FROM tickets
    GROUP BY subscriber_id
),
high_prio AS (
    SELECT
        subscriber_id,
        COUNT(*) AS high_priority_tickets
    FROM tickets
    WHERE priority = 'High'
    GROUP BY subscriber_id
),
monthly_pivoted AS (
    SELECT
        subscriber_id,
        MAX(CASE WHEN month = '2026-09' THEN data_gb END) AS usage_sep_gb,
        MAX(CASE WHEN month = '2026-10' THEN data_gb END) AS usage_oct_gb
    FROM monthly_usage
    GROUP BY subscriber_id
),
rolling_3m AS (
    SELECT
        subscriber_id,
        month,
        AVG(data_gb) OVER (
            PARTITION BY subscriber_id
            ORDER BY month ASC
            ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
        ) AS rolling_avg_gb
    FROM monthly_usage
),
usage_feat AS (
    SELECT
        p.subscriber_id,
        ROUND(
            CASE
                WHEN p.usage_sep_gb IS NULL OR p.usage_sep_gb = 0 THEN NULL
                ELSE ((p.usage_oct_gb - p.usage_sep_gb) * 100.0) / p.usage_sep_gb
            END,
            2
        ) AS usage_change_pct,
        ROUND(r.rolling_avg_gb, 2) AS usage_3m_avg_gb
    FROM monthly_pivoted p
    LEFT JOIN rolling_3m r
        ON p.subscriber_id = r.subscriber_id
       AND r.month = '2026-10'
)
SELECT
    s.subscriber_id,
    pl.line,
    s.contract,
    s.tenure_months,
    s.monthly_charges_inr,
    s.support_calls_30d,
    s.autopay,
    ta.tickets_90d,
    ta.avg_resolution_hours,
    hp.high_priority_tickets,
    uf.usage_change_pct,
    uf.usage_3m_avg_gb,
    s.cancellation_reason,
    s.retention_offer_declined,
    s.churned
FROM subscribers s
INNER JOIN plans pl ON s.plan_id = pl.plan_id
LEFT JOIN ticket_agg ta ON s.subscriber_id = ta.subscriber_id
LEFT JOIN high_prio hp ON s.subscriber_id = hp.subscriber_id
LEFT JOIN usage_feat uf ON s.subscriber_id = uf.subscriber_id
ORDER BY s.subscriber_id ASC;
