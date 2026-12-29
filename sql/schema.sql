-- ====================================================================
-- Database Schema: payment_optimization
-- Main Table + 8 Aggregation Tables with Production B-Tree Indexes
-- ====================================================================

-- 1. Main Transaction Table
CREATE TABLE IF NOT EXISTS payment_transactions (
    transaction_id VARCHAR(32) PRIMARY KEY,
    customer_id INT NOT NULL,
    transaction_date DATE NOT NULL,
    hour INT NOT NULL,
    day_of_week VARCHAR(16) NOT NULL,
    city VARCHAR(64) NOT NULL,
    city_tier INT NOT NULL,
    amount DECIMAL(10, 2) NOT NULL,
    merchant VARCHAR(64) NOT NULL,
    payment_method VARCHAR(32) NOT NULL,
    customer_segment VARCHAR(32) NOT NULL,
    account_age_days INT NOT NULL,
    is_success INT NOT NULL,
    failure_reason VARCHAR(64)
);

-- Production Indexes on payment_transactions
CREATE INDEX IF NOT EXISTS idx_txn_date ON payment_transactions (transaction_date);
CREATE INDEX IF NOT EXISTS idx_txn_method ON payment_transactions (payment_method);
CREATE INDEX IF NOT EXISTS idx_txn_city ON payment_transactions (city);
CREATE INDEX IF NOT EXISTS idx_txn_hour ON payment_transactions (hour);
CREATE INDEX IF NOT EXISTS idx_txn_segment ON payment_transactions (customer_segment);
CREATE INDEX IF NOT EXISTS idx_txn_composite ON payment_transactions (payment_method, hour, city_tier);

-- 2. Aggregation Table 1: payment_method_performance
CREATE TABLE IF NOT EXISTS payment_method_performance (
    payment_method VARCHAR(32) PRIMARY KEY,
    total_transactions INT NOT NULL,
    successful_transactions INT NOT NULL,
    failed_transactions INT NOT NULL,
    success_rate DECIMAL(6, 2) NOT NULL,
    avg_amount DECIMAL(10, 2) NOT NULL,
    total_gmv DECIMAL(14, 2) NOT NULL
);

-- 3. Aggregation Table 2: hourly_patterns
CREATE TABLE IF NOT EXISTS hourly_patterns (
    hour INT PRIMARY KEY,
    total_transactions INT NOT NULL,
    successful_transactions INT NOT NULL,
    success_rate DECIMAL(6, 2) NOT NULL,
    is_peak_hour INT NOT NULL,
    avg_amount DECIMAL(10, 2) NOT NULL
);

-- 4. Aggregation Table 3: geographic_performance
CREATE TABLE IF NOT EXISTS geographic_performance (
    city_tier INT NOT NULL,
    city VARCHAR(64) NOT NULL,
    payment_method VARCHAR(32) NOT NULL,
    total_transactions INT NOT NULL,
    successful_transactions INT NOT NULL,
    success_rate DECIMAL(6, 2) NOT NULL,
    avg_amount DECIMAL(10, 2) NOT NULL,
    total_gmv DECIMAL(14, 2) NOT NULL,
    PRIMARY KEY (city, payment_method)
);

-- 5. Aggregation Table 4: customer_segment_performance
CREATE TABLE IF NOT EXISTS customer_segment_performance (
    customer_segment VARCHAR(32) NOT NULL,
    payment_method VARCHAR(32) NOT NULL,
    total_transactions INT NOT NULL,
    successful_transactions INT NOT NULL,
    success_rate DECIMAL(6, 2) NOT NULL,
    avg_amount DECIMAL(10, 2) NOT NULL,
    avg_account_age DECIMAL(8, 2) NOT NULL,
    total_gmv DECIMAL(14, 2) NOT NULL,
    PRIMARY KEY (customer_segment, payment_method)
);

-- 6. Aggregation Table 5: failure_analysis
CREATE TABLE IF NOT EXISTS failure_analysis (
    payment_method VARCHAR(32) NOT NULL,
    failure_reason VARCHAR(64) NOT NULL,
    failure_count INT NOT NULL,
    percentage_of_method_failures DECIMAL(6, 2) NOT NULL,
    PRIMARY KEY (payment_method, failure_reason)
);

-- 7. Aggregation Table 6: merchant_performance
CREATE TABLE IF NOT EXISTS merchant_performance (
    merchant VARCHAR(64) NOT NULL,
    payment_method VARCHAR(32) NOT NULL,
    total_transactions INT NOT NULL,
    successful_transactions INT NOT NULL,
    success_rate DECIMAL(6, 2) NOT NULL,
    avg_amount DECIMAL(10, 2) NOT NULL,
    total_gmv DECIMAL(14, 2) NOT NULL,
    PRIMARY KEY (merchant, payment_method)
);

-- 8. Aggregation Table 7: time_series_daily
CREATE TABLE IF NOT EXISTS time_series_daily (
    transaction_date DATE NOT NULL,
    payment_method VARCHAR(32) NOT NULL,
    total_transactions INT NOT NULL,
    successful_transactions INT NOT NULL,
    success_rate DECIMAL(6, 2) NOT NULL,
    daily_gmv DECIMAL(14, 2) NOT NULL,
    PRIMARY KEY (transaction_date, payment_method)
);

-- 9. Aggregation Table 8: cost_analysis
CREATE TABLE IF NOT EXISTS cost_analysis (
    payment_method VARCHAR(32) PRIMARY KEY,
    total_attempts INT NOT NULL,
    successful_transactions INT NOT NULL,
    success_rate DECIMAL(6, 2) NOT NULL,
    mdr_rate DECIMAL(6, 4) NOT NULL,
    total_gmv DECIMAL(14, 2) NOT NULL,
    nominal_cost DECIMAL(12, 2) NOT NULL,
    cost_per_successful_txn DECIMAL(8, 2) NOT NULL
);
