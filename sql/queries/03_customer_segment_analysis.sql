-- Query 3: Customer Segment Analysis
-- Evaluates success rates, average ticket size, and user tenure across Premium, Mid-Tier, and New/Low segments.
SELECT 
    customer_segment,
    payment_method,
    COUNT(*) AS total_transactions,
    ROUND(AVG(is_success) * 100.0, 2) AS success_rate,
    ROUND(AVG(amount), 2) AS avg_amount,
    ROUND(AVG(account_age_days), 1) AS avg_account_age_days,
    ROUND(SUM(amount) / 10000000.0, 2) AS gmv_in_crores
FROM payment_transactions
GROUP BY customer_segment, payment_method
ORDER BY customer_segment, success_rate DESC;
