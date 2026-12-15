import ssl
ssl._create_default_https_context = ssl._create_unverified_context

import os
import hashlib
import yaml
import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score


# Custom transformer for outlier clipping (fits quantiles on train only)
class OutlierClipper(BaseEstimator, TransformerMixin):
    def __init__(self, lower_q=0.01, upper_q=0.99):
        self.lower_q = lower_q
        self.upper_q = upper_q
        self.bounds_ = {}

    def fit(self, X, y=None):
        X_df = pd.DataFrame(X)
        for col in X_df.columns:
            self.bounds_[col] = (
                X_df[col].quantile(self.lower_q),
                X_df[col].quantile(self.upper_q)
            )
        return self

    def transform(self, X):
        X_df = pd.DataFrame(X).copy()
        for col, (low, high) in self.bounds_.items():
            X_df[col] = X_df[col].clip(lower=low, upper=high)
        return X_df.values


def load_config(path="config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def ingest_data(config):
    os.makedirs("data", exist_ok=True)
    try:
        print("[Ingestion] Attempting to download UCI Adult dataset via fetch_openml...")
        dataset = fetch_openml(
            name=config["data"]["name"],
            version=config["data"]["version"],
            as_frame=True
        )
        df = dataset.frame
    except Exception as e:
        print(f"[Ingestion] OpenML network error encountered: {e}")
        print("[Ingestion] Falling back to direct UCI repository download...")
        df = pd.read_csv(
            "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data",
            header=None,
            names=[
                "age", "workclass", "fnlwgt", "education", "education-num", 
                "marital-status", "occupation", "relationship", "race", "sex", 
                "capital-gain", "capital-loss", "hours-per-week", "native-country", "income"
            ]
        )

    # Rename target column to 'income' if named 'class'
    if "class" in df.columns:
        df = df.rename(columns={"class": "income"})
    
    # Clean whitespace strings
    for col in df.select_dtypes(include=['object', 'category']).columns:
        df[col] = df[col].astype(str).str.strip()

    df.to_csv(config["paths"]["raw_data"], index=False)
    print(f"[Ingestion] Logged Row Count: {df.shape[0]}, Column Count: {df.shape[1]}")
    return df


def validate_and_audit(df, config):
    report_lines = ["# Lab 4: Data Validation & Label-Quality Report\n"]
    report_lines.append(f"**Dataset Dimensions:** {df.shape[0]} rows, {df.shape[1]} columns\n")

    # 1. Schema & Types Check
    expected_schema = {
        "age": "int", "workclass": "category", "fnlwgt": "int",
        "education": "category", "education-num": "int", "marital-status": "category",
        "occupation": "category", "relationship": "category", "race": "category",
        "sex": "category", "capital-gain": "int", "capital-loss": "int",
        "hours-per-week": "int", "native-country": "category", "income": "category"
    }
    report_lines.append("## 1. Schema & Type Checks")
    for col, expected_type in expected_schema.items():
        actual_dtype = str(df[col].dtype)
        report_lines.append(f"- `{col}`: expected `{expected_type}`, found `{actual_dtype}`")

    # 2. Range Checks
    ranges = {
        "age": (17, 90),
        "hours-per-week": (1, 99),
        "capital-gain": (0, 99999),
        "capital-loss": (0, 4356)
    }
    report_lines.append("\n## 2. Range Violations")
    for col, (low, high) in ranges.items():
        violations = df[(df[col] < low) | (df[col] > high)].shape[0]
        report_lines.append(f"- `{col}` [{low}, {high}]: **{violations}** violations")

    # 3. Missing Values ('?' or NaN)
    report_lines.append("\n## 3. Missing Value Policy ('?' or NaN)")
    for col in df.columns:
        q_count = (df[col].astype(str) == "?").sum()
        na_count = df[col].isna().sum()
        total_missing = q_count + na_count
        if total_missing > 0:
            report_lines.append(f"- `{col}`: {total_missing} missing values (`?`={q_count}, `NaN`={na_count})")

    # 4. Label-Quality Audit
    feature_cols = [c for c in df.columns if c != "income"]
    grouped = df.groupby(feature_cols, observed=True)["income"].nunique()
    conflicting_groups = grouped[grouped > 1].count()
    report_lines.append("\n## 4. Label-Quality Audit")
    report_lines.append(f"- **Duplicate-Conflict Count:** {conflicting_groups} duplicate feature combinations have conflicting `income` labels.")

    sample_50 = df.sample(n=50, random_state=config["data"]["random_state"])
    impossible_age = sample_50[(sample_50["age"] < 17) | (sample_50["age"] > 90)].shape[0]
    impossible_hours = sample_50[(sample_50["hours-per-week"] < 1) | (sample_50["hours-per-week"] > 99)].shape[0]
    report_lines.append(f"- **50-Row Random Sample Audit:** Checked 50 rows against data dictionary; found {impossible_age} age anomalies and {impossible_hours} work-hour anomalies.")

    with open(config["paths"]["validation_report"], "w") as f:
        f.write("\n".join(report_lines))
    print(f"[Validation] Report saved to {config['paths']['validation_report']}")


def build_preprocessor(numeric_cols, categorical_cols):
    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("clipper", OutlierClipper(lower_q=0.01, upper_q=0.99)),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    return ColumnTransformer(transformers=[
        ("num", numeric_pipeline, numeric_cols),
        ("cat", categorical_pipeline, categorical_cols)
    ])


def evaluate_baseline(X_tr, y_tr, X_te, y_te):
    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(X_tr, y_tr)
    preds = clf.predict(X_te)
    acc = accuracy_score(y_te, preds)
    f1 = f1_score(y_te, preds, pos_label=">50K")
    return acc, f1, clf


def compute_sha256(filepath):
    sha256 = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def main():
    config = load_config()
    os.makedirs("results", exist_ok=True)

    # Step 1 & 2: Ingest & Validate
    df = ingest_data(config)
    validate_and_audit(df, config)

    # Convert '?' to NaN for imputation
    df_clean = df.replace("?", np.nan)

    # Step 3: Stratified Split 70/30 BEFORE cleaning
    X = df_clean.drop(columns=["income"])
    y = df_clean["income"].astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config["data"]["test_size"],
        stratify=y,
        random_state=config["data"]["random_state"]
    )

    # Drop exact duplicates from TRAIN ONLY
    train_combined = pd.concat([X_train, y_train], axis=1)
    before_dedup = len(train_combined)
    train_combined = train_combined.drop_duplicates()
    print(f"[Cleaning] Dropped {before_dedup - len(train_combined)} exact duplicates from train set. Test untouched ({len(X_test)} rows).")

    X_train = train_combined.drop(columns=["income"])
    y_train = train_combined["income"]

    # Base features evaluation
    num_cols_base = ["age", "fnlwgt", "education-num", "capital-gain", "capital-loss", "hours-per-week"]
    cat_cols = ["workclass", "education", "marital-status", "occupation", "relationship", "race", "sex", "native-country"]

    prep_base = build_preprocessor(num_cols_base, cat_cols)
    X_tr_base = prep_base.fit_transform(X_train)
    X_te_base = prep_base.transform(X_test)
    acc_base, f1_base, model_base = evaluate_baseline(
        X_tr_base, y_train, X_te_base, y_test
    )

    # Step 4: Feature Engineering
    for split_df in [X_train, X_test]:
        split_df["capital_net"] = split_df["capital-gain"] - split_df["capital-loss"]
        split_df["hours_per_age"] = split_df["hours-per-week"] / (split_df["age"] - 16)

    num_cols_eng = num_cols_base + ["capital_net", "hours_per_age"]
    prep_eng = build_preprocessor(num_cols_eng, cat_cols)
    X_tr_eng = prep_eng.fit_transform(X_train)
    X_te_eng = prep_eng.transform(X_test)

    acc_eng, f1_eng, model_eng = evaluate_baseline(
        X_tr_eng, y_train, X_te_eng, y_test
    )

    # Save trained baseline model
    joblib.dump(model_eng, "results/baseline_model.joblib")

    # Save metrics as JSON
    import json

    metrics = {
        "model": "Logistic Regression",
        "feature_set": "With Derived Features",
        "accuracy": float(acc_eng),
        "f1_score": float(f1_eng)
    }

    with open("results/metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    print("[Pipeline] Baseline model and metrics.json saved successfully.")

    # Save fitted preprocessor
    joblib.dump(prep_eng, config["paths"]["preprocessor"])
    print(f"[Pipeline] Saved fitted preprocessor to {config['paths']['preprocessor']}")

    # Save processed data & compute SHA256 hash
    pd.DataFrame(X_tr_eng).to_csv(config["paths"]["processed_train"], index=False)
    pd.DataFrame(X_te_eng).to_csv(config["paths"]["processed_test"], index=False)

    train_hash = compute_sha256(config["paths"]["processed_train"])
    test_hash = compute_sha256(config["paths"]["processed_test"])

    hash_record = {
        "config": config,
        "sha256_hashes": {
            "processed_train": train_hash,
            "processed_test": test_hash
        }
    }

    with open(config["paths"]["hash_file"], "w") as f:
        yaml.dump(hash_record, f, sort_keys=False)

    # Save Metrics Report
    metrics_md = (
        "# Baseline Model Evaluation (Logistic Regression)\n\n"
        "| Feature Set | Accuracy | F1 Score (`>50K`) |\n"
        "| :--- | :---: | :---: |\n"
        f"| Without Derived Features | {acc_base:.4f} | {f1_base:.4f} |\n"
        f"| With Derived Features (`capital_net`, `hours_per_age`) | {acc_eng:.4f} | {f1_eng:.4f} |\n"
    )

    with open(config["paths"]["metrics_report"], "w") as f:
        f.write(metrics_md)

    print(f"[Evaluation] Without FE -> Acc: {acc_base:.4f}, F1: {f1_base:.4f}")
    print(f"[Evaluation] With FE -> Acc: {acc_eng:.4f}, F1: {f1_eng:.4f}")
    print(f"[Reproducibility] SHA256 hashes stored in {config['paths']['hash_file']}")


if __name__ == "__main__":
    main()
