"""
IBM Telco Customer Churn Prediction Pipeline
=============================================
Author: Kwame Baafi
Date: July 2026

End-to-end reproducible pipeline covering:
    1. Data loading and exploratory data analysis (EDA)
    2. Data cleaning, feature engineering, and preprocessing
    3. Model training (Logistic Regression, Random Forest, XGBoost)
    4. Hyperparameter tuning (RandomizedSearchCV)
    5. Model evaluation (accuracy, precision, recall, F1, ROC AUC)
    6. Model interpretation using SHAP

Usage:
    python churn_prediction_pipeline.py

Requirements:
    pandas, numpy, matplotlib, seaborn, scikit-learn, xgboost, shap,
    imbalanced-learn, joblib

Input:
    IBM_Telco_customer_churn_IBM_dataset.csv
    (IBM Watson Analytics Telco Customer Churn dataset)

Output:
    ./charts/           -- all EDA and results visualisations (PNG)
    ./results_table.csv -- model comparison table
    ./results.json       -- model comparison + best hyperparameters
    ./shap_importance.csv -- global SHAP feature importance ranking
    ./*.joblib            -- trained models, for reuse without retraining
"""

import json
import warnings

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
import xgboost as xgb
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    train_test_split,
)
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
DATA_PATH = "IBM_Telco_customer_churn_IBM_dataset.csv"
CHARTS_DIR = "charts"
COLORS = ["#2E5FA3", "#E8743B"]

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 130

import os

os.makedirs(CHARTS_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. DATA LOADING
# ---------------------------------------------------------------------------
def load_data(path: str) -> pd.DataFrame:
    """Load the raw IBM Telco Customer Churn dataset."""
    df = pd.read_csv(path)
    # Total Charges is stored as text in the raw file and contains 11 blank
    # values corresponding to customers with zero tenure (new customers with
    # no billing history yet). Impute these as 0 rather than dropping them.
    df["Total Charges"] = pd.to_numeric(df["Total Charges"], errors="coerce").fillna(0)
    return df


# ---------------------------------------------------------------------------
# 2. EXPLORATORY DATA ANALYSIS
# ---------------------------------------------------------------------------
def run_eda(df: pd.DataFrame) -> None:
    """Generate and save the core set of EDA visualisations."""

    # Churn class distribution
    fig, ax = plt.subplots(figsize=(5, 4))
    counts = df["Churn Label"].value_counts()
    ax.bar(counts.index, counts.values, color=COLORS)
    for i, v in enumerate(counts.values):
        ax.text(i, v + 50, f"{v}\n({v / len(df) * 100:.1f}%)", ha="center", fontweight="bold")
    ax.set_title("Customer Churn Distribution")
    ax.set_ylabel("Number of Customers")
    plt.tight_layout()
    plt.savefig(f"{CHARTS_DIR}/01_churn_distribution.png")
    plt.close()

    # Churn rate by contract type
    fig, ax = plt.subplots(figsize=(6, 4))
    ct = pd.crosstab(df["Contract"], df["Churn Label"], normalize="index") * 100
    ct = ct.loc[["Month-to-month", "One year", "Two year"]]
    ct.plot(kind="bar", ax=ax, color=COLORS)
    ax.set_title("Churn Rate by Contract Type")
    ax.set_ylabel("% of Customers")
    ax.set_xlabel("")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(f"{CHARTS_DIR}/02_churn_by_contract.png")
    plt.close()

    # Tenure distribution by churn status
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.histplot(data=df, x="Tenure Months", hue="Churn Label", bins=30, kde=True,
                 ax=ax, palette=COLORS, alpha=0.6)
    ax.set_title("Tenure Distribution by Churn Status")
    ax.set_xlabel("Tenure (Months)")
    plt.tight_layout()
    plt.savefig(f"{CHARTS_DIR}/03_tenure_by_churn.png")
    plt.close()

    # Monthly charges by churn status
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.boxplot(data=df, x="Churn Label", y="Monthly Charges", hue="Churn Label",
                ax=ax, palette=COLORS, legend=False)
    ax.set_title("Monthly Charges by Churn Status")
    plt.tight_layout()
    plt.savefig(f"{CHARTS_DIR}/04_monthly_charges_by_churn.png")
    plt.close()

    # Churn rate by internet service type
    fig, ax = plt.subplots(figsize=(6, 4))
    ct2 = pd.crosstab(df["Internet Service"], df["Churn Label"], normalize="index") * 100
    ct2.plot(kind="bar", ax=ax, color=COLORS)
    ax.set_title("Churn Rate by Internet Service Type")
    ax.set_ylabel("% of Customers")
    ax.set_xlabel("")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(f"{CHARTS_DIR}/05_churn_by_internet.png")
    plt.close()

    # Churn rate by payment method
    fig, ax = plt.subplots(figsize=(7, 4))
    ct3 = pd.crosstab(df["Payment Method"], df["Churn Label"], normalize="index") * 100
    ct3 = ct3.sort_values("Yes", ascending=False)
    ct3.plot(kind="bar", ax=ax, color=COLORS)
    ax.set_title("Churn Rate by Payment Method")
    ax.set_ylabel("% of Customers")
    ax.set_xlabel("")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(f"{CHARTS_DIR}/06_churn_by_payment.png")
    plt.close()

    # Correlation heatmap of numeric features
    fig, ax = plt.subplots(figsize=(6, 5))
    numeric_cols = ["Tenure Months", "Monthly Charges", "Total Charges", "CLTV", "Churn Value"]
    corr = df[numeric_cols].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax, square=True)
    ax.set_title("Correlation Matrix (Numeric Features)")
    plt.tight_layout()
    plt.savefig(f"{CHARTS_DIR}/07_correlation_heatmap.png")
    plt.close()

    # Top stated reasons for churn (qualitative cross-check)
    fig, ax = plt.subplots(figsize=(7, 5))
    reasons = df["Churn Reason"].value_counts().head(10)
    ax.barh(reasons.index[::-1], reasons.values[::-1], color="#E8743B")
    ax.set_title("Top 10 Stated Reasons for Churn")
    ax.set_xlabel("Number of Customers")
    plt.tight_layout()
    plt.savefig(f"{CHARTS_DIR}/08_churn_reasons.png")
    plt.close()

    print("EDA charts saved to", CHARTS_DIR)


# ---------------------------------------------------------------------------
# 3. PREPROCESSING AND FEATURE ENGINEERING
# ---------------------------------------------------------------------------
def preprocess(df: pd.DataFrame):
    """Clean, engineer features, and encode the dataset for modelling."""

    target = df["Churn Value"].copy()

    # Drop identifiers, geographic fields (high cardinality, low predictive
    # value at individual level), and fields that would leak the target:
    #   - Churn Score is IBM's own precomputed churn probability
    #   - CLTV is a downstream business metric, not an independent predictor
    #   - Churn Reason is only populated for churned customers
    drop_cols = [
        "CustomerID", "Count", "Country", "State", "City", "Zip Code", "Lat Long",
        "Latitude", "Longitude", "Churn Label", "Churn Value", "Churn Score",
        "Churn Reason", "CLTV",
    ]
    X = df.drop(columns=drop_cols)

    # --- Feature engineering ---
    X["Avg Monthly Spend"] = X["Total Charges"] / X["Tenure Months"].replace(0, 1)
    X["Tenure Years"] = X["Tenure Months"] / 12
    X["New Customer"] = (X["Tenure Months"] <= 6).astype(int)

    service_cols = [
        "Phone Service", "Multiple Lines", "Internet Service", "Online Security",
        "Online Backup", "Device Protection", "Tech Support", "Streaming TV",
        "Streaming Movies",
    ]

    def count_active_services(row) -> int:
        return sum(
            row[s] not in ["No", "No phone service", "No internet service"]
            for s in service_cols
        )

    X["Total Services"] = X.apply(count_active_services, axis=1)

    # One-hot encode remaining categorical variables
    cat_cols = X.select_dtypes(include=["object"]).columns.tolist()
    X_encoded = pd.get_dummies(X, columns=cat_cols, drop_first=True)

    return X_encoded, target


# ---------------------------------------------------------------------------
# 4. MODEL TRAINING AND EVALUATION
# ---------------------------------------------------------------------------
def evaluate_model(name, model, X_test, y_test, y_prob, results: dict) -> None:
    """Compute and store standard classification metrics for a fitted model."""
    y_pred = model.predict(X_test)
    results[name] = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob),
    }
    print(f"{name}: {results[name]}")


def train_and_evaluate(X_encoded: pd.DataFrame, target: pd.Series):
    """Train Logistic Regression, Random Forest, and XGBoost (baseline +
    tuned), and return fitted models plus a results dictionary."""

    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded, target, test_size=0.2, stratify=target, random_state=RANDOM_STATE
    )

    # Standardise features for the linear model
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # SMOTE (training data only) for the linear model, which benefits most
    # from balanced classes. Tree-based models instead use class weighting
    # (class_weight / scale_pos_weight) rather than synthetic oversampling.
    smote = SMOTE(random_state=RANDOM_STATE)
    X_train_scaled_sm, y_train_scaled_sm = smote.fit_resample(X_train_scaled, y_train)

    results = {}

    # --- Logistic Regression (baseline, SMOTE-balanced) ---
    lr = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    lr.fit(X_train_scaled_sm, y_train_scaled_sm)
    prob = lr.predict_proba(X_test_scaled)[:, 1]
    evaluate_model("Logistic Regression", lr, X_test_scaled, y_test, prob, results)

    # --- Random Forest (balanced class weights) ---
    rf = RandomForestClassifier(
        n_estimators=300, max_depth=10, class_weight="balanced",
        random_state=RANDOM_STATE, n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    prob = rf.predict_proba(X_test)[:, 1]
    evaluate_model("Random Forest", rf, X_test, y_test, prob, results)

    # --- XGBoost baseline ---
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    xgb_base = xgb.XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        scale_pos_weight=scale_pos_weight, eval_metric="logloss",
        random_state=RANDOM_STATE,
    )
    xgb_base.fit(X_train, y_train)
    prob = xgb_base.predict_proba(X_test)[:, 1]
    evaluate_model("XGBoost (baseline)", xgb_base, X_test, y_test, prob, results)

    # --- XGBoost tuned via RandomizedSearchCV ---
    param_grid = {
        "max_depth": [3, 4, 5],
        "learning_rate": [0.03, 0.05, 0.1],
        "n_estimators": [200, 300, 400],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.8, 1.0],
    }
    xgb_clf = xgb.XGBClassifier(
        scale_pos_weight=scale_pos_weight, eval_metric="logloss", random_state=RANDOM_STATE
    )
    search = RandomizedSearchCV(
        xgb_clf, param_grid, n_iter=20, scoring="roc_auc",
        cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE),
        random_state=RANDOM_STATE, n_jobs=-1, verbose=0,
    )
    search.fit(X_train, y_train)
    best_xgb = search.best_estimator_
    prob = best_xgb.predict_proba(X_test)[:, 1]
    evaluate_model("XGBoost (tuned)", best_xgb, X_test, y_test, prob, results)
    print("Best XGBoost hyperparameters:", search.best_params_)

    # Persist results and models for reuse
    with open("results.json", "w") as f:
        json.dump({"results": results, "best_params": search.best_params_}, f, indent=2)
    pd.DataFrame(results).T.to_csv("results_table.csv")

    joblib.dump(best_xgb, "best_xgb.joblib")
    joblib.dump(rf, "rf_model.joblib")
    joblib.dump(lr, "lr_model.joblib")
    joblib.dump(scaler, "scaler.joblib")

    return {
        "lr": lr, "rf": rf, "xgb_base": xgb_base, "best_xgb": best_xgb,
        "scaler": scaler, "X_train": X_train, "X_test": X_test,
        "y_train": y_train, "y_test": y_test,
        "X_test_scaled": X_test_scaled, "results": results,
    }


# ---------------------------------------------------------------------------
# 5. EVALUATION VISUALISATIONS
# ---------------------------------------------------------------------------
def plot_evaluation(models: dict) -> None:
    """Generate ROC curve comparison, confusion matrix, and metric bar chart."""

    lr, rf, best_xgb = models["lr"], models["rf"], models["best_xgb"]
    X_test, X_test_scaled, y_test = models["X_test"], models["X_test_scaled"], models["y_test"]

    # ROC curve comparison
    fig, ax = plt.subplots(figsize=(6, 5))
    model_map = {
        "Logistic Regression": (lr, X_test_scaled),
        "Random Forest": (rf, X_test),
        "XGBoost (Tuned)": (best_xgb, X_test),
    }
    for (name, (m, X_te)), c in zip(model_map.items(), ["#888888", "#2E5FA3", "#E8743B"]):
        prob = m.predict_proba(X_te)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, prob)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, label=f"{name} (AUC={roc_auc:.3f})", color=c, linewidth=2)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve Comparison")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(f"{CHARTS_DIR}/09_roc_comparison.png")
    plt.close()

    # Confusion matrix for the best model
    pred = best_xgb.predict(X_test)
    cm = confusion_matrix(y_test, pred)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["No Churn", "Churn"]).plot(
        ax=ax, cmap="Blues", colorbar=False
    )
    ax.set_title("Confusion Matrix - Tuned XGBoost")
    plt.tight_layout()
    plt.savefig(f"{CHARTS_DIR}/10_confusion_matrix.png")
    plt.close()

    # Metric comparison bar chart
    res_df = pd.DataFrame(models["results"]).T
    fig, ax = plt.subplots(figsize=(8, 5))
    res_df[["accuracy", "precision", "recall", "f1", "roc_auc"]].plot(
        kind="bar", ax=ax, color=["#2E5FA3", "#5B8DC7", "#E8743B", "#F0A868", "#4C956C"]
    )
    ax.set_title("Model Performance Comparison")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    ax.legend(loc="lower right", ncol=2)
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig(f"{CHARTS_DIR}/11_model_comparison.png")
    plt.close()

    print("Evaluation charts saved to", CHARTS_DIR)


# ---------------------------------------------------------------------------
# 6. MODEL INTERPRETATION (SHAP)
# ---------------------------------------------------------------------------
def run_shap_analysis(best_xgb, X_test: pd.DataFrame) -> pd.Series:
    """Compute SHAP values for the best model and save summary plots."""

    explainer = shap.TreeExplainer(best_xgb)
    shap_values = explainer.shap_values(X_test)

    plt.figure(figsize=(8, 6))
    shap.summary_plot(shap_values, X_test, show=False, max_display=12)
    plt.title("SHAP Feature Importance - Tuned XGBoost")
    plt.tight_layout()
    plt.savefig(f"{CHARTS_DIR}/12_shap_summary.png", bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(7, 6))
    shap.summary_plot(shap_values, X_test, plot_type="bar", show=False, max_display=12)
    plt.title("Mean |SHAP value| by Feature")
    plt.tight_layout()
    plt.savefig(f"{CHARTS_DIR}/13_shap_bar.png", bbox_inches="tight")
    plt.close()

    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    feature_importance = pd.Series(mean_abs_shap, index=X_test.columns).sort_values(ascending=False)
    feature_importance.to_csv("shap_importance.csv")

    print("\nTop 10 SHAP feature importances:")
    print(feature_importance.head(10))

    return feature_importance


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
    print("Loading data...")
    df = load_data(DATA_PATH)
    print(f"Loaded {len(df)} records, churn rate = {df['Churn Value'].mean():.2%}")

    print("\nRunning EDA...")
    run_eda(df)

    print("\nPreprocessing and feature engineering...")
    X_encoded, target = preprocess(df)
    print(f"Final feature count after encoding: {X_encoded.shape[1]}")

    print("\nTraining and evaluating models...")
    models = train_and_evaluate(X_encoded, target)

    print("\nGenerating evaluation visualisations...")
    plot_evaluation(models)

    print("\nRunning SHAP interpretation...")
    run_shap_analysis(models["best_xgb"], models["X_test"])

    print("\nPipeline complete. See results_table.csv, results.json, "
          "shap_importance.csv, and the charts/ directory for outputs.")


if __name__ == "__main__":
    main()
