-- Query 1: Peak Hour Impact (8 PM - 10 PM vs Off-Peak)
-- Compares UPI and Credit Card success rates and transaction volumes during evening rush hours.
WITH HourlyStats AS (
    SELECT 
        CASE 
            WHEN hour BETWEEN 20 AND 22 THEN 'Peak Hours (8PM-10PM)'
            ELSE 'Off-Peak Hours'
        END AS time_window,
        payment_method,
        COUNT(*) AS total_transactions,
        SUM(is_success) AS successful_transactions,
        ROUND(AVG(is_success) * 100.0, 2) AS success_rate,
        ROUND(SUM(amount), 2) AS total_volume
    FROM payment_transactions
    WHERE payment_method IN ('UPI', 'Credit_Card')
    GROUP BY 
        CASE WHEN hour BETWEEN 20 AND 22 THEN 'Peak Hours (8PM-10PM)' ELSE 'Off-Peak Hours' END,
        payment_method
)
SELECT 
    time_window,
    payment_method,
    total_transactions,
    successful_transactions,
    success_rate,
    total_volume,
    ROUND(total_volume * 100.0 / SUM(total_volume) OVER(), 2) AS pct_of_volume
FROM HourlyStats
ORDER BY time_window, payment_method DESC;
