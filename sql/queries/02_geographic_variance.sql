-- Query 2: Geographic Variance Analysis
-- Evaluates success rates across cities and tiers vs the national baseline to highlight infrastructure drop-offs.
WITH NationalBaseline AS (
    SELECT 
        payment_method,
        ROUND(AVG(is_success) * 100.0, 2) AS national_avg_success
    FROM payment_transactions
    GROUP BY payment_method
),
CityStats AS (
    SELECT 
        city_tier,
        city,
        p.payment_method,
        COUNT(*) AS total_transactions,
        SUM(p.is_success) AS successful_transactions,
        ROUND(AVG(p.is_success) * 100.0, 2) AS success_rate,
        b.national_avg_success,
        ROUND(AVG(p.is_success) * 100.0 - b.national_avg_success, 2) AS variance_from_national
    FROM payment_transactions p
    JOIN NationalBaseline b ON p.payment_method = b.payment_method
    GROUP BY city_tier, city, p.payment_method, b.national_avg_success
)
SELECT 
    city_tier,
    city,
    payment_method,
    total_transactions,
    success_rate,
    national_avg_success,
    variance_from_national
FROM CityStats
ORDER BY city_tier ASC, variance_from_national ASC;
