# Data Card & Problem Definition: UCI Adult Income Pipeline

## 1. Problem Definition

The objective of this machine learning pipeline is to predict whether an individual's annual income exceeds $50,000 (`income >50K`) based on demographic and employment attributes extracted from the 1994 US Census database.

- **Inputs:** 14 mixed numerical and categorical features (`age`, `workclass`, `fnlwgt`, `education`, `education-num`, `marital-status`, `occupation`, `relationship`, `race`, `sex`, `capital-gain`, `capital-loss`, `hours-per-week`, `native-country`).
- **Output:** Binary classification target (`<=50K` vs. `>50K`).
- **Success Metrics:** Classification Accuracy and F1-Score (evaluated on the positive `>50K` class to account for class imbalance).
- **Operational Constraints:** Strict zero-data-leakage architecture (stratified 70/30 train-test split executed prior to imputation, percentile outlier clipping, and duplicate removal) and end-to-end single-command reproducibility.

---

## 2. Dataset Overview & Provenance

- **Dataset Name:** UCI Adult Dataset (Census Income)
- **Source:** UCI Machine Learning Repository / OpenML (`fetch_openml(name='adult', version=2)`)
- **Original Extraction:** Extracted by Barry Becker from the 1994 U.S. Census Bureau database.
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0)
- **Dataset Size:** 48,842 raw instances and 15 columns (14 features + 1 target label). Split 70/30 stratified into 34,189 training rows (prior to train-only deduplication) and 14,653 untouched test rows.

---

## 3. Data Processing & Integrity

- **Missing Value Handling:** Raw `'?'` entries are treated as missing (`NaN`). Imputation is fit strictly on the training split using median values for numerical features and mode (most frequent) values for categorical features.
- **Outlier Treatment:** Numerical features are clipped at the 1st and 99th percentiles computed exclusively from the training distribution.
- **Engineered Features:** `capital_net` (`capital-gain - capital-loss`) and `hours_per_age` (`hours-per-week / (age - 16)`).
- **Reproducibility & Verification:** Processed artifacts are verified via SHA256 cryptographic hashes stored alongside pipeline parameters in `results/dataset_hash.yaml`.

---

## 4. Known Biases & Limitations

- **Historical & Temporal Bias:** Data reflects 1994 U.S. socioeconomic conditions, wage distributions, and occupational structures, making it unrepresentative of modern income thresholds.
- **Demographic Representation:** The dataset exhibits significant demographic skew, with over-representation of White and Male respondents, alongside higher positive label (`>50K`) rates among male records compared to female records.
- **Label Noise:** Duplicate-conflict audits reveal identical feature profiles assigned conflicting income labels due to census sampling weights (`fnlwgt`) and bucketed reporting.

---

## 5. Privacy & Ethical Considerations

- **Anonymization:** Personally identifiable information (names, Social Security Numbers, exact addresses) was removed prior to public release.
- **Re-identification Risk:** While anonymized, combinations of quasi-identifiers (`age`, `sex`, `race`, `occupation`, `native-country`, `education`) could theoretically carry re-identification risk if cross-referenced with external 1994 public records.
- **Downstream Fairness:** Models trained on this dataset risk perpetuating historical gender and racial wage disparities if deployed in credit, hiring, or financial decision-making without fairness constraints.
