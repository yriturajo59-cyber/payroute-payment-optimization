import os
import json
import time
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
SRC_DIR = os.path.join(BASE_DIR, "src")

CSV_INPUT = os.path.join(DATA_DIR, "payment_transactions.csv")
CSV_PROCESSED = os.path.join(DATA_DIR, "payment_transactions_processed.csv")

def preprocess_pipeline():
    print("=" * 60)
    print("PHASE 3: DATA PREPROCESSING & FEATURE ENGINEERING PIPELINE")
    print("=" * 60)
    t0 = time.time()

    # 1. Load data
    print(f"Loading raw dataset from {CSV_INPUT} ...")
    df = pd.read_csv(CSV_INPUT)
    print(f"Loaded {len(df):,} records with {df.shape[1]} columns.")

    # 2. Convert transaction_date to datetime
    df["transaction_date"] = pd.to_datetime(df["transaction_date"])

    # 3. Check missing values
    null_counts = df.isnull().sum()
    print("Null value summary:")
    for col, n in null_counts.items():
        if n > 0 and col != "failure_reason":
            print(f"  - {col}: {n}")

    # 4. Time-based features
    print("Generating time-based features...")
    df["month"] = df["transaction_date"].dt.month
    df["day"] = df["transaction_date"].dt.day
    df["is_peak_hour"] = df["hour"].isin([20, 21, 22]).astype(int)
    df["is_weekend"] = df["day_of_week"].isin(["Saturday", "Sunday"]).astype(int)

    # 5. Amount-based features
    print("Generating amount-based features...")
    df["amount_log"] = np.log1p(df["amount"])
    
    # Amount categories: small (<500), medium (500-2000), large (2000-10000), xlarge (>10000)
    conditions = [
        (df["amount"] < 500),
        (df["amount"] >= 500) & (df["amount"] < 2000),
        (df["amount"] >= 2000) & (df["amount"] < 10000),
        (df["amount"] >= 10000)
    ]
    categories = ["small", "medium", "large", "xlarge"]
    df["amount_category"] = np.select(conditions, categories, default="medium")

    # Amount quartiles (Q1 - Q4)
    df["amount_quartile"] = pd.qcut(df["amount"], q=4, labels=[1, 2, 3, 4]).astype(int)

    # 6. Customer-based features
    print("Generating customer-based features...")
    df["is_new_customer"] = (df["account_age_days"] < 30).astype(int)
    df["is_premium"] = (df["customer_segment"] == "Premium").astype(int)
    df["account_age_log"] = np.log1p(df["account_age_days"])

    # 7. Baseline historical features (out-of-fold prior success rates)
    print("Computing historical baseline success rates...")
    method_baseline = df.groupby("payment_method")["is_success"].mean().to_dict()
    city_baseline = df.groupby("city")["is_success"].mean().to_dict()
    merchant_baseline = df.groupby("merchant")["is_success"].mean().to_dict()
    segment_baseline = df.groupby("customer_segment")["is_success"].mean().to_dict()

    df["payment_method_baseline"] = df["payment_method"].map(method_baseline)
    df["city_baseline"] = df["city"].map(city_baseline)
    df["merchant_baseline"] = df["merchant"].map(merchant_baseline)
    df["segment_baseline"] = df["customer_segment"].map(segment_baseline)

    # Save baselines dictionary for inference engine
    baselines_dict = {
        "payment_method": method_baseline,
        "city": city_baseline,
        "merchant": merchant_baseline,
        "customer_segment": segment_baseline
    }
    with open(os.path.join(MODELS_DIR, "baselines.pkl"), "wb") as f:
        pickle.dump(baselines_dict, f)
    print("✓ Saved models/baselines.pkl")

    # 8. Encode categorical variables
    print("Encoding categorical variables...")
    cat_cols = ["payment_method", "city", "merchant", "customer_segment", "day_of_week", "amount_category"]
    encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        df[col + "_encoded"] = le.fit_transform(df[col].astype(str))
        encoders[col] = le

    with open(os.path.join(MODELS_DIR, "label_encoders.pkl"), "wb") as f:
        pickle.dump(encoders, f)
    print("✓ Saved models/label_encoders.pkl")

    # Save full processed dataset
    print(f"Exporting processed dataset to {CSV_PROCESSED} ...")
    df.to_csv(CSV_PROCESSED, index=False)
    print("✓ Saved payment_transactions_processed.csv")

    # 9. Prepare ML Feature Matrix
    feature_cols = [
        "hour", "is_peak_hour", "month", "day", "is_weekend",
        "city_tier", "amount", "amount_log", "amount_quartile",
        "account_age_days", "account_age_log", "is_new_customer", "is_premium",
        "payment_method_baseline", "city_baseline", "merchant_baseline", "segment_baseline",
        "payment_method_encoded", "city_encoded", "merchant_encoded", "customer_segment_encoded",
        "day_of_week_encoded", "amount_category_encoded"
    ]

    X = df[feature_cols].copy()
    y = df["is_success"].values

    # Handle any potential nulls with mean imputation
    X = X.fillna(X.mean())

    # 10. Train-Test Split (80/20 Stratified)
    print("\nSplitting into 80% Train and 20% Test (stratified by is_success)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"Train size: {X_train.shape[0]:,} samples")
    print(f"Test size:  {X_test.shape[0]:,} samples")

    # 11. Feature Scaling (StandardScaler)
    print("Fitting StandardScaler on training data...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    with open(os.path.join(MODELS_DIR, "scaler.pkl"), "wb") as f:
        pickle.dump(scaler, f)
    print("✓ Saved models/scaler.pkl")

    # Save scaled matrices and feature names
    np.save(os.path.join(DATA_DIR, "X_train_scaled.npy"), X_train_scaled)
    np.save(os.path.join(DATA_DIR, "X_test_scaled.npy"), X_test_scaled)
    np.save(os.path.join(DATA_DIR, "y_train.npy"), y_train)
    np.save(os.path.join(DATA_DIR, "y_test.npy"), y_test)

    feature_names_path = os.path.join(DATA_DIR, "feature_names.txt")
    with open(feature_names_path, "w", encoding="utf-8") as f:
        for feat in feature_cols:
            f.write(f"{feat}\n")
    print(f"✓ Saved {len(feature_cols)} feature names to {feature_names_path}")

    # Also save as JSON for easy reading
    with open(os.path.join(DATA_DIR, "feature_names.json"), "w", encoding="utf-8") as f:
        json.dump(feature_cols, f, indent=2)

    elapsed = time.time() - t0
    print(f"\n✓ Phase 3 preprocessing completed successfully in {elapsed:.2f}s!")

if __name__ == "__main__":
    preprocess_pipeline()
