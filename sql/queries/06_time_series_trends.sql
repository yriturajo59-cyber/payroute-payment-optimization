-- Query 6: Time-Series Trends (Monthly & Quarterly Evolution)
-- Tracks monthly volumes, success rates, and seasonality across the calendar year 2024.
SELECT 
    SUBSTR(transaction_date, 1, 7) AS year_month,
    payment_method,
    COUNT(*) AS total_transactions,
    SUM(is_success) AS successful_transactions,
    ROUND(AVG(is_success) * 100.0, 2) AS success_rate,
    ROUND(SUM(amount) / 100000.0, 2) AS gmv_in_lakhs
FROM payment_transactions
GROUP BY SUBSTR(transaction_date, 1, 7), payment_method
ORDER BY year_month, payment_method;
