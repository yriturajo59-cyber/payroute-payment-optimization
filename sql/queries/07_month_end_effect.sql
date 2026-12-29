-- Query 7: Month-End Salary Depletion Effect
-- Compares Days 26-31 (month-end cash/limit crunch) vs Days 1-10 (post-salary liquidity).
SELECT 
    CASE 
        WHEN CAST(SUBSTR(transaction_date, 9, 2) AS INT) >= 26 THEN 'Month-End (Days 26-31)'
        WHEN CAST(SUBSTR(transaction_date, 9, 2) AS INT) <= 10 THEN 'Month-Start (Days 1-10)'
        ELSE 'Mid-Month (Days 11-25)'
    END AS period_of_month,
    payment_method,
    COUNT(*) AS total_transactions,
    ROUND(AVG(is_success) * 100.0, 2) AS success_rate,
    ROUND(AVG(amount), 2) AS avg_ticket_size
FROM payment_transactions
GROUP BY 
    CASE 
        WHEN CAST(SUBSTR(transaction_date, 9, 2) AS INT) >= 26 THEN 'Month-End (Days 26-31)'
        WHEN CAST(SUBSTR(transaction_date, 9, 2) AS INT) <= 10 THEN 'Month-Start (Days 1-10)'
        ELSE 'Mid-Month (Days 11-25)'
    END,
    payment_method
ORDER BY period_of_month, success_rate DESC;
