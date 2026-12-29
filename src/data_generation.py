import numpy as np
import pandas as pd
import time
import os

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(BASE_DIR, "data")
POWERBI_DIR = os.path.join(DATA_DIR, "powerbi")
SQL_DIR = os.path.join(BASE_DIR, "sql")
QUERIES_DIR = os.path.join(SQL_DIR, "queries")
MODELS_DIR = os.path.join(BASE_DIR, "models")
SRC_DIR = os.path.join(BASE_DIR, "src")
DOCS_DIR = os.path.join(BASE_DIR, "docs")

for d in [BASE_DIR, DATA_DIR, POWERBI_DIR, SQL_DIR, QUERIES_DIR, MODELS_DIR, SRC_DIR, DOCS_DIR]:
    os.makedirs(d, exist_ok=True)

def generate_transactions(n=500000, seed=42):
    print(f"Generating {n:,} realistic Indian fintech payment transactions...")
    t0 = time.time()
    np.random.seed(seed)

    # 1. Identifiers
    txn_ids = [f"TXN_{10000000 + i}" for i in range(n)]
    customer_ids = np.random.randint(1, 100001, size=n)

    # 2. Dates & Temporal
    # 2024-01-01 to 2024-12-31 (366 days in leap year 2024)
    start_date = pd.Timestamp("2024-01-01")
    random_days = np.random.randint(0, 366, size=n)
    dates = start_date + pd.to_timedelta(random_days, unit="D")
    
    # Hourly distribution with lunch peak (12-14) and evening peak (20-22)
    hour_weights = [
        0.015, 0.008, 0.005, 0.004, 0.005, 0.010, # 0 - 5
        0.020, 0.035, 0.050, 0.060, 0.065, 0.070, # 6 - 11
        0.080, 0.085, 0.065, 0.055, 0.050, 0.055, # 12 - 17
        0.070, 0.085, 0.090, 0.080, 0.055, 0.030  # 18 - 23
    ]
    hour_weights = np.array(hour_weights) / sum(hour_weights)
    hours = np.random.choice(np.arange(24), size=n, p=hour_weights)

    day_of_weeks = dates.day_name()
    day_of_months = dates.day

    # 3. Cities & Tiers
    city_tier_map = {
        "Delhi": 1, "Mumbai": 1, "Bangalore": 1,
        "Pune": 2, "Jaipur": 2, "Lucknow": 2, "Indore": 2,
        "Ahmednagar": 3, "Jharkhand": 3, "Chhattisgarh": 3
    }
    cities_pool = list(city_tier_map.keys())
    city_weights = [
        0.22, 0.20, 0.18,        # Tier 1 (60%)
        0.08, 0.06, 0.06, 0.05,  # Tier 2 (25%)
        0.06, 0.05, 0.04         # Tier 3 (15%)
    ]
    city_weights = np.array(city_weights) / sum(city_weights)
    cities = np.random.choice(cities_pool, size=n, p=city_weights)
    city_tiers = np.array([city_tier_map[c] for c in cities])

    # 4. Merchants
    merchants_pool = ["Flipkart", "Amazon", "Swiggy", "Zomato", "Blinkit", "Myntra"]
    merchant_weights = [0.28, 0.26, 0.16, 0.14, 0.09, 0.07]
    merchant_weights = np.array(merchant_weights) / sum(merchant_weights)
    merchants = np.random.choice(merchants_pool, size=n, p=merchant_weights)

    # 5. Customer Segment & Account Age
    segments_pool = ["Premium", "Mid-Tier", "New/Low"]
    segment_weights = [0.15, 0.55, 0.30]
    segments = np.random.choice(segments_pool, size=n, p=segment_weights)

    account_age_days = np.random.randint(1, 1001, size=n)
    # Adjust account age for New/Low segment to reflect more new users
    mask_new_low = (segments == "New/Low")
    account_age_days[mask_new_low] = np.random.randint(1, 365, size=mask_new_low.sum())

    # 6. Payment Methods based on segment
    # New/Low has 0% Credit Card
    methods_pool = ["UPI", "Credit_Card", "Wallet", "BNPL"]
    payment_methods = np.empty(n, dtype=object)

    # For Premium: high Card, UPI, BNPL
    mask_prem = (segments == "Premium")
    payment_methods[mask_prem] = np.random.choice(
        methods_pool, size=mask_prem.sum(), p=[0.45, 0.40, 0.05, 0.10]
    )

    # For Mid-Tier: UPI dominant, some card, wallet, BNPL
    mask_mid = (segments == "Mid-Tier")
    payment_methods[mask_mid] = np.random.choice(
        methods_pool, size=mask_mid.sum(), p=[0.60, 0.15, 0.12, 0.13]
    )

    # For New/Low: 0% Credit Card, heavy UPI, Wallet, BNPL
    payment_methods[mask_new_low] = np.random.choice(
        ["UPI", "Wallet", "BNPL"], size=mask_new_low.sum(), p=[0.65, 0.20, 0.15]
    )

    # 7. Amount: Lognormal distribution scaled to ₹100 - ₹50,000
    raw_amount = np.random.lognormal(mean=6.8, sigma=1.1, size=n)
    raw_amount[mask_prem] *= 2.2
    raw_amount[mask_new_low] *= 0.65
    amounts = np.clip(raw_amount, 100, 50000).round(2)

    # 8. Success Probability Modeling (Applying realistic fintech constraints)
    base_success = {
        "UPI": 0.95,
        "Credit_Card": 0.97,
        "Wallet": 0.93,
        "BNPL": 0.94
    }
    prob_success = np.array([base_success[m] for m in payment_methods])

    # (A) Peak Hour Effect: 8 PM - 10 PM (20-22)
    is_peak = (hours >= 20) & (hours <= 22)
    # UPI drops 8-10% during peak hours
    upi_peak_mask = is_peak & (payment_methods == "UPI")
    prob_success[upi_peak_mask] -= np.random.uniform(0.08, 0.10, size=upi_peak_mask.sum())
    # Credit card drops only 1-2% during peak
    card_peak_mask = is_peak & (payment_methods == "Credit_Card")
    prob_success[card_peak_mask] -= np.random.uniform(0.01, 0.02, size=card_peak_mask.sum())
    # Off-peak UPI boost (1-2% better)
    upi_offpeak_mask = (~is_peak) & (payment_methods == "UPI")
    prob_success[upi_offpeak_mask] += 0.015

    # (B) Geographic Variance:
    # Tier-1: 99% UPI, 98% Card
    t1_upi = (city_tiers == 1) & (payment_methods == "UPI")
    prob_success[t1_upi] = np.clip(prob_success[t1_upi] + 0.04, 0, 0.99)
    t1_card = (city_tiers == 1) & (payment_methods == "Credit_Card")
    prob_success[t1_card] = np.clip(prob_success[t1_card] + 0.01, 0, 0.985)

    # Tier-2: 94% UPI, 89% Card
    t2_upi = (city_tiers == 2) & (payment_methods == "UPI")
    prob_success[t2_upi] = np.clip(prob_success[t2_upi] - 0.01, 0, 0.94)
    t2_card = (city_tiers == 2) & (payment_methods == "Credit_Card")
    prob_success[t2_card] = np.clip(prob_success[t2_card] - 0.08, 0, 0.89)

    # Tier-3: 88% UPI, 76% Card
    t3_upi = (city_tiers == 3) & (payment_methods == "UPI")
    prob_success[t3_upi] = np.clip(prob_success[t3_upi] - 0.07, 0, 0.88)
    t3_card = (city_tiers == 3) & (payment_methods == "Credit_Card")
    prob_success[t3_card] = np.clip(prob_success[t3_card] - 0.21, 0, 0.76)

    # (C) Customer Segment:
    prob_success[mask_prem] = np.clip(prob_success[mask_prem] + 0.04, 0, 0.99)
    prob_success[mask_new_low] = np.clip(prob_success[mask_new_low] - 0.04, 0.50, 0.92)

    # (D) Amount Effect:
    small_amt_mask = (amounts < 500)
    prob_success[small_amt_mask] = np.clip(prob_success[small_amt_mask] + 0.02, 0, 0.99)
    large_amt_mask = (amounts > 5000)
    prob_success[large_amt_mask] = np.clip(prob_success[large_amt_mask] - 0.04, 0.40, 0.95)

    # (E) New Customer Effect (<30 days): 3-5% lower
    new_user_mask = (account_age_days < 30)
    prob_success[new_user_mask] -= np.random.uniform(0.03, 0.05, size=new_user_mask.sum())

    # (F) Month-End Effect (Days 26-31): 2-3% higher failure rate
    month_end_mask = (day_of_months >= 26)
    prob_success[month_end_mask] -= np.random.uniform(0.02, 0.03, size=month_end_mask.sum())

    # Final clipping
    prob_success = np.clip(prob_success, 0.30, 0.995)

    # 9. Realize Success binary (0 or 1)
    random_draw = np.random.rand(n)
    is_success = (random_draw < prob_success).astype(int)

    # 10. Failure Reasons
    failure_reasons = np.array([None] * n, dtype=object)
    failed_indices = np.where(is_success == 0)[0]

    for idx in failed_indices:
        m = payment_methods[idx]
        h = hours[idx]
        tier = city_tiers[idx]
        dom = day_of_months[idx]
        amt = amounts[idx]

        if m == "UPI":
            if h in [20, 21, 22]:
                weights = [0.60, 0.15, 0.15, 0.10]
            elif tier == 3:
                weights = [0.35, 0.40, 0.15, 0.10]
            else:
                weights = [0.30, 0.20, 0.35, 0.15]
            reasons = ["BANK_SERVER_TIMEOUT", "NETWORK_LATENCY", "INSUFFICIENT_FUNDS", "INCORRECT_PIN"]
            failure_reasons[idx] = np.random.choice(reasons, p=weights)

        elif m == "Credit_Card":
            if amt > 5000:
                weights = [0.55, 0.30, 0.15]
                reasons = ["CREDIT_LIMIT_EXCEEDED", "OTP_EXPIRED", "NETWORK_LATENCY"]
            else:
                weights = [0.45, 0.40, 0.15]
                reasons = ["OTP_EXPIRED", "CREDIT_LIMIT_EXCEEDED", "NETWORK_LATENCY"]
            failure_reasons[idx] = np.random.choice(reasons, p=weights)

        elif m == "Wallet":
            if dom >= 26:
                weights = [0.70, 0.20, 0.10]
            else:
                weights = [0.50, 0.30, 0.20]
            reasons = ["INSUFFICIENT_FUNDS", "NETWORK_LATENCY", "OTP_EXPIRED"]
            failure_reasons[idx] = np.random.choice(reasons, p=weights)

        else: # BNPL
            if dom >= 26 or amt > 3000:
                weights = [0.65, 0.25, 0.10]
            else:
                weights = [0.45, 0.35, 0.20]
            reasons = ["CREDIT_LIMIT_EXCEEDED", "INSUFFICIENT_FUNDS", "NETWORK_LATENCY"]
            failure_reasons[idx] = np.random.choice(reasons, p=weights)

    # 11. Create DataFrame
    df = pd.DataFrame({
        "transaction_id": txn_ids,
        "customer_id": customer_ids,
        "transaction_date": dates.strftime("%Y-%m-%d"),
        "hour": hours,
        "day_of_week": day_of_weeks,
        "city": cities,
        "city_tier": city_tiers,
        "amount": amounts,
        "merchant": merchants,
        "payment_method": payment_methods,
        "customer_segment": segments,
        "account_age_days": account_age_days,
        "is_success": is_success,
        "failure_reason": failure_reasons
    })

    elapsed = time.time() - t0
    print(f"Generated {len(df):,} transactions in {elapsed:.2f}s.")
    print(f"Overall Success Rate: {df['is_success'].mean() * 100:.2f}%")
    return df

if __name__ == "__main__":
    df = generate_transactions(500000)
    out_path = os.path.join(DATA_DIR, "payment_transactions.csv")
    print(f"Saving to {out_path} ...")
    df.to_csv(out_path, index=False)
    print(f"✓ payment_transactions.csv saved successfully! Size: {os.path.getsize(out_path):,} bytes")
