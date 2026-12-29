-- Query 5: Cost Per Successful Transaction (MDR & Failure Cost Load)
-- Computes the true effective cost per successful payment accounting for failed attempts.
WITH CostBase AS (
    SELECT 
        payment_method,
        COUNT(*) AS attempts,
        SUM(is_success) AS successful,
        ROUND(AVG(is_success) * 100.0, 2) AS success_rate,
        ROUND(SUM(amount), 2) AS total_gmv,
        CASE 
            WHEN payment_method = 'UPI' THEN 0.0000
            WHEN payment_method = 'Wallet' THEN 0.0110
            WHEN payment_method = 'Credit_Card' THEN 0.0165
            WHEN payment_method = 'BNPL' THEN 0.0190
        END AS mdr_rate
    FROM payment_transactions
    GROUP BY payment_method
)
SELECT 
    payment_method,
    attempts,
    successful,
    success_rate,
    ROUND(mdr_rate * 100.0, 2) AS mdr_pct,
    ROUND(total_gmv * mdr_rate, 2) AS total_mdr_paid,
    ROUND((total_gmv * mdr_rate) / successful, 2) AS effective_cost_per_success,
    ROUND((attempts - successful) * 12.50, 2) AS estimated_retry_overhead_cost
FROM CostBase
ORDER BY effective_cost_per_success ASC;
