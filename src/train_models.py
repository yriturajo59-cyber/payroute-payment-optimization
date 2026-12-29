import os
import json
import time
import pickle
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, roc_curve
)

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
DOCS_DIR = os.path.join(BASE_DIR, "docs")
SRC_DIR = os.path.join(BASE_DIR, "src")

def train_and_evaluate():
    print("=" * 70)
    print("PHASE 4: MACHINE LEARNING MODEL TRAINING & BENCHMARKING")
    print("=" * 70)
    t_start = time.time()

    # 1. Load scaled matrices
    print("Loading scaled feature matrices and labels...")
    X_train = np.load(os.path.join(DATA_DIR, "X_train_scaled.npy"))
    X_test = np.load(os.path.join(DATA_DIR, "X_test_scaled.npy"))
    y_train = np.load(os.path.join(DATA_DIR, "y_train.npy"))
    y_test = np.load(os.path.join(DATA_DIR, "y_test.npy"))

    with open(os.path.join(DATA_DIR, "feature_names.json"), "r", encoding="utf-8") as f:
        feature_names = json.load(f)

    print(f"X_train shape: {X_train.shape} | X_test shape: {X_test.shape}")
    print(f"Positive class (is_success=1) share: {y_train.mean() * 100:.2f}%\n")

    results = []
    models_dict = {}

    # -------------------------------------------------------------
    # MODEL 1: Logistic Regression
    # -------------------------------------------------------------
    print("-" * 50)
    print("Training Model 1: Logistic Regression (Baseline)...")
    t0 = time.time()
    lr = LogisticRegression(max_iter=1000, random_state=42, solver='lbfgs', n_jobs=-1)
    lr.fit(X_train, y_train)
    lr_train_time = time.time() - t0

    y_pred_lr = lr.predict(X_test)
    y_prob_lr = lr.predict_proba(X_test)[:, 1]

    metrics_lr = {
        "Model": "Logistic Regression",
        "Accuracy": round(accuracy_score(y_test, y_pred_lr) * 100, 2),
        "Precision": round(precision_score(y_test, y_pred_lr) * 100, 2),
        "Recall": round(recall_score(y_test, y_pred_lr) * 100, 2),
        "F1-Score": round(f1_score(y_test, y_pred_lr) * 100, 2),
        "ROC-AUC": round(roc_auc_score(y_test, y_prob_lr), 4),
        "Train_Time_Sec": round(lr_train_time, 2)
    }
    cm_lr = confusion_matrix(y_test, y_pred_lr)
    results.append(metrics_lr)
    models_dict["logistic_regression"] = lr
    print(f"✓ Logistic Regression completed in {lr_train_time:.2f}s | Acc: {metrics_lr['Accuracy']}% | AUC: {metrics_lr['ROC-AUC']}")

    # -------------------------------------------------------------
    # MODEL 2: Random Forest
    # -------------------------------------------------------------
    print("-" * 50)
    print("Training Model 2: Random Forest (n_estimators=100, max_depth=15)...")
    t0 = time.time()
    rf = RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    rf_train_time = time.time() - t0

    y_pred_rf = rf.predict(X_test)
    y_prob_rf = rf.predict_proba(X_test)[:, 1]

    metrics_rf = {
        "Model": "Random Forest",
        "Accuracy": round(accuracy_score(y_test, y_pred_rf) * 100, 2),
        "Precision": round(precision_score(y_test, y_pred_rf) * 100, 2),
        "Recall": round(recall_score(y_test, y_pred_rf) * 100, 2),
        "F1-Score": round(f1_score(y_test, y_pred_rf) * 100, 2),
        "ROC-AUC": round(roc_auc_score(y_test, y_prob_rf), 4),
        "Train_Time_Sec": round(rf_train_time, 2)
    }
    cm_rf = confusion_matrix(y_test, y_pred_rf)
    results.append(metrics_rf)
    models_dict["random_forest"] = rf
    print(f"✓ Random Forest completed in {rf_train_time:.2f}s | Acc: {metrics_rf['Accuracy']}% | AUC: {metrics_rf['ROC-AUC']}")

    # -------------------------------------------------------------
    # MODEL 3: Gradient Boosting (HistGradientBoosting / GBDT)
    # -------------------------------------------------------------
    print("-" * 50)
    print("Training Model 3: Gradient Boosting Classifier (Production GBDT)...")
    t0 = time.time()
    gb = HistGradientBoostingClassifier(max_iter=100, max_depth=5, learning_rate=0.1, random_state=42)
    gb.fit(X_train, y_train)
    gb_train_time = time.time() - t0

    y_pred_gb = gb.predict(X_test)
    y_prob_gb = gb.predict_proba(X_test)[:, 1]

    metrics_gb = {
        "Model": "Gradient Boosting",
        "Accuracy": round(accuracy_score(y_test, y_pred_gb) * 100, 2),
        "Precision": round(precision_score(y_test, y_pred_gb) * 100, 2),
        "Recall": round(recall_score(y_test, y_pred_gb) * 100, 2),
        "F1-Score": round(f1_score(y_test, y_pred_gb) * 100, 2),
        "ROC-AUC": round(roc_auc_score(y_test, y_prob_gb), 4),
        "Train_Time_Sec": round(gb_train_time, 2)
    }
    cm_gb = confusion_matrix(y_test, y_pred_gb)
    results.append(metrics_gb)
    models_dict["gradient_boosting"] = gb
    print(f"✓ Gradient Boosting completed in {gb_train_time:.2f}s | Acc: {metrics_gb['Accuracy']}% | AUC: {metrics_gb['ROC-AUC']}")

    # -------------------------------------------------------------
    # MODEL COMPARISON SUMMARY TABLE
    # -------------------------------------------------------------
    df_results = pd.DataFrame(results)
    print("\n" + "=" * 75)
    print("MODEL PERFORMANCE COMPARISON (TEST SET: 100,000 SAMPLES)")
    print("=" * 75)
    print(df_results.to_string(index=False))

    # Save metrics table
    df_results.to_csv(os.path.join(DOCS_DIR, "model_comparison_metrics.csv"), index=False)

    # -------------------------------------------------------------
    # FEATURE IMPORTANCE EXTRACTION (Random Forest Top 15)
    # -------------------------------------------------------------
    importances = rf.feature_importances_
    indices = np.argsort(importances)[::-1]
    top_15_features = []
    print("\nTOP 15 FEATURE IMPORTANCES (Random Forest):")
    for rank in range(15):
        idx = indices[rank]
        feat_name = feature_names[idx]
        feat_imp = round(float(importances[idx]) * 100, 2)
        top_15_features.append({"rank": rank + 1, "feature": feat_name, "importance_pct": feat_imp})
        print(f"  {rank+1:2d}. {feat_name:28s} : {feat_imp:5.2f}%")

    with open(os.path.join(DOCS_DIR, "top_15_feature_importance.json"), "w", encoding="utf-8") as f:
        json.dump(top_15_features, f, indent=2)

    # -------------------------------------------------------------
    # CONFUSION MATRICES & SERIALIZE MODELS
    # -------------------------------------------------------------
    cms = {
        "logistic_regression": cm_lr.tolist(),
        "random_forest": cm_rf.tolist(),
        "gradient_boosting": cm_gb.tolist()
    }
    with open(os.path.join(DOCS_DIR, "confusion_matrices.json"), "w", encoding="utf-8") as f:
        json.dump(cms, f, indent=2)

    print("\nSaving trained models to models/ ...")
    for name, model in models_dict.items():
        pkl_path = os.path.join(MODELS_DIR, f"{name}.pkl")
        with open(pkl_path, "wb") as f:
            pickle.dump(model, f)
        print(f"✓ Saved {pkl_path}")

    total_time = time.time() - t_start
    print(f"\n✓ Phase 4 complete! All 3 models trained and saved in {total_time:.2f}s.")

if __name__ == "__main__":
    train_and_evaluate()
