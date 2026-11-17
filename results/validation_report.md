# Lab 4: Data Validation & Label-Quality Report

**Dataset Dimensions:** 48842 rows, 15 columns

## 1. Schema & Type Checks
- `age`: expected `int`, found `int64`
- `workclass`: expected `category`, found `object`
- `fnlwgt`: expected `int`, found `int64`
- `education`: expected `category`, found `object`
- `education-num`: expected `int`, found `int64`
- `marital-status`: expected `category`, found `object`
- `occupation`: expected `category`, found `object`
- `relationship`: expected `category`, found `object`
- `race`: expected `category`, found `object`
- `sex`: expected `category`, found `object`
- `capital-gain`: expected `int`, found `int64`
- `capital-loss`: expected `int`, found `int64`
- `hours-per-week`: expected `int`, found `int64`
- `native-country`: expected `category`, found `object`
- `income`: expected `category`, found `object`

## 2. Range Violations
- `age` [17, 90]: **0** violations
- `hours-per-week` [1, 99]: **0** violations
- `capital-gain` [0, 99999]: **0** violations
- `capital-loss` [0, 4356]: **0** violations

## 3. Missing Value Policy ('?' or NaN)

## 4. Label-Quality Audit
- **Duplicate-Conflict Count:** 5 duplicate feature combinations have conflicting `income` labels.
- **50-Row Random Sample Audit:** Checked 50 rows against data dictionary; found 0 age anomalies and 0 work-hour anomalies.