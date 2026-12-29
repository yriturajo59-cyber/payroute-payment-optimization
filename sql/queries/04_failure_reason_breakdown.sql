-- Query 4: Failure Reason Breakdown
-- Analyzes root-cause failure distributions and percentages for each payment method.
WITH MethodFailures AS (
    SELECT 
        payment_method,
        failure_reason,
        COUNT(*) AS failure_count,
        SUM(COUNT(*)) OVER(PARTITION BY payment_method) AS total_method_failures
    FROM payment_transactions
    WHERE is_success = 0
    GROUP BY payment_method, failure_reason
)
SELECT 
    payment_method,
    failure_reason,
    failure_count,
    ROUND(failure_count * 100.0 / total_method_failures, 2) AS pct_of_method_failures
FROM MethodFailures
ORDER BY payment_method, failure_count DESC;
