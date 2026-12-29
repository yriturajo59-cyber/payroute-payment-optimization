-- Query 8: Merchant Performance Analysis
-- Identifies transaction volumes, ticket sizes, and payment method success rates across platforms.
SELECT 
    merchant,
    payment_method,
    COUNT(*) AS total_transactions,
    ROUND(AVG(is_success) * 100.0, 2) AS success_rate,
    ROUND(AVG(amount), 2) AS avg_order_value,
    ROUND(SUM(amount) / 10000000.0, 2) AS gmv_in_crores
FROM payment_transactions
GROUP BY merchant, payment_method
ORDER BY merchant, total_transactions DESC;
