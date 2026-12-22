# 🏠 House Price Prediction — Linear Regression

> **Oasis Infobyte (OIBSIP)** · Level 2, Task 1 · Data Analytics Internship

Predicting house sale prices (`SalePrice`) using Linear Regression, Ridge, and Lasso on the Kaggle Ames Housing dataset.

---

# 📌 Overview
- **Dataset:** `train.csv` (1,460 rows, 81 columns)
- **Target:** `SalePrice` (skewness: `1.883`)
- **Split:** 80% Train / 20% Test (`random_state=42`)
- **Stack:** Python · pandas · NumPy · scikit-learn · Matplotlib · Seaborn

---

# ⚙️ Workflow
1. **EDA:** Checked missing values (19 columns), summary statistics, and target distribution.
2. **Preprocessing:** Median imputation + `StandardScaler` (numeric) and mode imputation + `OneHotEncoder` (categorical) inside a `Pipeline`.
3. **Modeling:** Trained OLS Linear Regression, Ridge, and Lasso.
4. **Diagnostics:** Evaluated via MSE, RMSE, R², Actual vs. Predicted plot, Residual plot, and coefficient analysis.

---

# 📊 Model Performance

| Model | MSE | RMSE | R² |
| :--- | :---: | :---: | :---: |
| **Lasso (`alpha=100`)** | **805,104,033.36** | **$28,374.36** | **0.8950** |
| Linear Regression (OLS) | 868,709,180.54 | $29,473.87 | 0.8867 |
| Ridge (`alpha=10`) | 939,196,249.49 | $30,646.31 | 0.8776 |
| Lasso (`alpha=500`) | 1,020,569,482.58 | $31,946.35 | 0.8669 |
| Ridge (`alpha=100`) | 1,058,509,759.32 | $32,534.75 | 0.8620 |

---

# 💡 Key Takeaways
- **Top Drivers:** `OverallQual` (r = `0.791`) and `GrLivArea` (r = `0.709`) have the strongest positive correlation with price.
- **Residuals:** Centered near zero, though variance widens on higher-priced homes (heteroscedasticity).
- **Next Step:** Experiment with a `log1p(SalePrice)` target transformation to stabilize high-value residuals.

---

# 📁 Files
- `house_price_prediction.ipynb` — Complete notebook with code, plots, and analysis.