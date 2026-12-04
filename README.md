# Week 1 Task: Python for Machine Learning & Data Preprocessing

AI Pioneers Internship (Machine Learning), Yuva Intern.

## What this project does
Generates a deliberately messy customer dataset (500 customers plus 15 duplicates) and cleans it step by step with Python, NumPy and Pandas.

## Preprocessing steps
1. Load and inspect the data (shape, missing values, duplicates)
2. Remove duplicate rows
3. Standardise text (gender and city spellings, whitespace, case)
4. Fix data types (dates to datetime, membership to category)
5. Replace invalid values (impossible ages) with NaN
6. Cap outliers in annual_income using the IQR rule
7. Impute missing values (median, mean, mode)
8. Feature engineering (tenure_days, income_per_age)
9. Encode categoricals (binary, ordinal, one-hot)
10. Scale numeric features (z-score and min-max)
11. Exploratory plots and correlation matrix, then save the result

## Files
- `preprocess.py` : the full pipeline
- `raw_data.csv` : messy input data
- `cleaned_data.csv` : final preprocessed data (500 rows, 25 columns)
- `outliers.png`, `eda.png` : plots
- `correlation.csv` : correlation matrix
- `Week1_Report.docx` : written report

## Run
```bash
pip install pandas numpy matplotlib
python preprocess.py
```
