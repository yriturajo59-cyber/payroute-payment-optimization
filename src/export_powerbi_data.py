import os
import pandas as pd
import numpy as np

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(BASE_DIR, "data")
POWERBI_DIR = os.path.join(DATA_DIR, "powerbi")
os.makedirs(POWERBI_DIR, exist_ok=True)

CSV_INPUT = os.path.join(DATA_DIR, "payment_transactions.csv")

def generate_powerbi_csvs():
    print("=" * 65)
    print("PHASE 6: GENERATING 7 POWERBI-OPTIMIZED CSV DATASETS")
    print("=" * 65)

    print(f"Reading transaction dataset from {CSV_INPUT} ...")
    df = pd.read_csv(CSV_INPUT)
    print(f"Loaded {len(df):,} records.")

    # 1. powerbi_summary_metrics.csv
    total_txns = len(df)
    success_txns = int(df["is_success"].sum())
    failed_txns = total_txns - success_txns
    overall_success_rate = round(float(df["is_success"].mean() * 100), 2)
    total_gmv_cr = round(float(df["amount"].sum() / 10000000.0), 2)
    est_profit_cr = round(total_gmv_cr * 0.025, 2) # 2.5% take rate
    lost_gmv_cr = round(float(df[df["is_success"] == 0]["amount"].sum() / 10000000.0), 2)

    df_summary = pd.DataFrame([{
        "Metric": "Total Transactions", "Value": f"{total_txns:,}", "Numeric_Value": total_txns
    }, {
        "Metric": "Successful Transactions", "Value": f"{success_txns:,}", "Numeric_Value": success_txns
    }, {
        "Metric": "Failed Transactions", "Value": f"{failed_txns:,}", "Numeric_Value": failed_txns
    }, {
        "Metric": "Overall Success Rate (%)", "Value": f"{overall_success_rate}%", "Numeric_Value": overall_success_rate
    }, {
        "Metric": "Total GMV (₹ Cr)", "Value": f"₹{total_gmv_cr:,.2f} Cr", "Numeric_Value": total_gmv_cr
    }, {
        "Metric": "Est. Platform Profit (₹ Cr)", "Value": f"₹{est_profit_cr:,.2f} Cr", "Numeric_Value": est_profit_cr
    }, {
        "Metric": "Est. Lost Revenue / GMV (₹ Cr)", "Value": f"₹{lost_gmv_cr:,.2f} Cr", "Numeric_Value": lost_gmv_cr
    }])
    p1 = os.path.join(POWERBI_DIR, "powerbi_summary_metrics.csv")
    df_summary.to_csv(p1, index=False)
    print(f"✓ 1. Created {p1}")

    # 2. powerbi_payment_performance.csv
    df_pm = df.groupby("payment_method").agg(
        Total=("transaction_id", "count"),
        Successful=("is_success", "sum"),
        Failed=("is_success", lambda x: (1 - x).sum()),
        Success_Rate=("is_success", lambda x: round(x.mean() * 100, 2)),
        Avg_Amount=("amount", lambda x: round(x.mean(), 2)),
        Total_GMV=("amount", lambda x: round(x.sum(), 2))
    ).reset_index().rename(columns={"payment_method": "Payment_Method"})
    p2 = os.path.join(POWERBI_DIR, "powerbi_payment_performance.csv")
    df_pm.to_csv(p2, index=False)
    print(f"✓ 2. Created {p2}")

    # 3. powerbi_hourly_patterns.csv
    df_hour = df.groupby("hour").agg(
        Total=("transaction_id", "count"),
        Successful=("is_success", "sum"),
        Success_Rate=("is_success", lambda x: round(x.mean() * 100, 2)),
        Avg_Amount=("amount", lambda x: round(x.mean(), 2))
    ).reset_index().rename(columns={"hour": "Hour"})
    df_hour["Is_Peak_Hour"] = df_hour["Hour"].isin([20, 21, 22]).astype(int)
    # Order columns
    df_hour = df_hour[["Hour", "Total", "Successful", "Success_Rate", "Is_Peak_Hour", "Avg_Amount"]]
    p3 = os.path.join(POWERBI_DIR, "powerbi_hourly_patterns.csv")
    df_hour.to_csv(p3, index=False)
    print(f"✓ 3. Created {p3}")

    # 4. powerbi_geographic_performance.csv
    tier_labels = {1: "Metro (Tier-1)", 2: "Tier-2 Growth", 3: "Tier-3 Emerging"}
    df_geo = df.groupby(["city_tier", "city", "payment_method"]).agg(
        Total=("transaction_id", "count"),
        Successful=("is_success", "sum"),
        Success_Rate=("is_success", lambda x: round(x.mean() * 100, 2)),
        Avg_Amount=("amount", lambda x: round(x.mean(), 2)),
        Total_GMV=("amount", lambda x: round(x.sum(), 2))
    ).reset_index().rename(columns={
        "city_tier": "City_Tier",
        "city": "City",
        "payment_method": "Payment_Method"
    })
    df_geo["Tier_Label"] = df_geo["City_Tier"].map(tier_labels)
    df_geo = df_geo[["City_Tier", "Tier_Label", "City", "Payment_Method", "Total", "Successful", "Success_Rate", "Avg_Amount", "Total_GMV"]]
    p4 = os.path.join(POWERBI_DIR, "powerbi_geographic_performance.csv")
    df_geo.to_csv(p4, index=False)
    print(f"✓ 4. Created {p4}")

    # 5. powerbi_segment_analysis.csv
    df_seg = df.groupby(["customer_segment", "payment_method"]).agg(
        Total=("transaction_id", "count"),
        Successful=("is_success", "sum"),
        Success_Rate=("is_success", lambda x: round(x.mean() * 100, 2)),
        Avg_Amount=("amount", lambda x: round(x.mean(), 2)),
        Avg_Account_Age=("account_age_days", lambda x: round(x.mean(), 1)),
        Total_GMV=("amount", lambda x: round(x.sum(), 2))
    ).reset_index().rename(columns={
        "customer_segment": "Customer_Segment",
        "payment_method": "Payment_Method"
    })
    p5 = os.path.join(POWERBI_DIR, "powerbi_segment_analysis.csv")
    df_seg.to_csv(p5, index=False)
    print(f"✓ 5. Created {p5}")

    # 6. powerbi_failure_reasons.csv
    df_fails = df[df["is_success"] == 0].copy()
    fail_counts = df_fails.groupby(["payment_method", "failure_reason"]).size().reset_index(name="Count")
    total_fails_by_method = df_fails.groupby("payment_method").size().to_dict()
    fail_counts["Percentage"] = fail_counts.apply(
        lambda row: round((row["Count"] / total_fails_by_method[row["payment_method"]]) * 100, 2), axis=1
    )
    fail_counts.rename(columns={
        "payment_method": "Payment_Method",
        "failure_reason": "Failure_Reason"
    }, inplace=True)
    p6 = os.path.join(POWERBI_DIR, "powerbi_failure_reasons.csv")
    fail_counts.to_csv(p6, index=False)
    print(f"✓ 6. Created {p6}")

    # 7. powerbi_timeseries.csv
    df_ts = df.groupby(["transaction_date", "payment_method"]).agg(
        Total=("transaction_id", "count"),
        Successful=("is_success", "sum"),
        Success_Rate=("is_success", lambda x: round(x.mean() * 100, 2)),
        GMV=("amount", lambda x: round(x.sum(), 2))
    ).reset_index().rename(columns={
        "transaction_date": "Date",
        "payment_method": "Payment_Method"
    })
    p7 = os.path.join(POWERBI_DIR, "powerbi_timeseries.csv")
    df_ts.to_csv(p7, index=False)
    print(f"✓ 7. Created {p7}")

    print("\n✓ All 7 PowerBI datasets exported successfully!")

if __name__ == "__main__":
    generate_powerbi_csvs()
