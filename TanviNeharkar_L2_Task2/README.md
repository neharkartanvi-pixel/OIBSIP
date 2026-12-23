# 🍷 Wine Quality Prediction — Multi-Class Classification

> **Oasis Infobyte (OIBSIP)** · Level 2, Task 2 · Data Analytics Internship

Predicting wine quality tiers from physicochemical properties using **Random Forest**, **SGD Classifier**, and **SVC (RBF)** on `WineQT.csv`.

---

### 📌 Overview
- **Dataset:** `WineQT.csv` (1,143 rows, 13 columns, 0 missing values, 0 duplicates; `Id` excluded)
- **Target Binning:** 3-class tiers — **Low (3–4: 39)**, **Medium (5–6: 945)**, **High (7–8: 159)**
- **Split:** Stratified 80% Train / 20% Test (`random_state=42`)
- **Stack:** Python · pandas · NumPy · scikit-learn · Matplotlib · Seaborn

---

### ⚙️ Workflow
1. **EDA:** Inspected class counts, feature histograms/KDEs, and correlation heatmap.
2. **Imbalance & Binning:** Addressed heavy concentration in scores 5–6 (82.7%) via 3-class grouping and `class_weight="balanced"`.
3. **Preprocessing:** Standardized features with `StandardScaler` inside a `Pipeline` (critical for SGD and SVC).
4. **Modeling & Diagnostics:** Evaluated accuracy, classification reports, confusion matrices, and Random Forest feature importances.

---

### 📊 Model Comparison

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | **0.8821** | **0.5586** | 0.5120 | **0.5287** | **0.8604** |
| SVC (RBF) | 0.6507 | 0.4949 | **0.7272** | 0.5151 | 0.6954 |
| SGD Classifier | 0.6157 | 0.4791 | 0.7044 | 0.4839 | 0.6690 |

---

### 💡 Key Takeaways
- **Top Drivers:** `volatile acidity` (0.1527), `alcohol` (0.1493), and `sulphates` (0.1171) lead Random Forest importance; `alcohol` (r = `0.485`) and `volatile acidity` (r = `-0.407`) show the strongest linear correlations with quality.
- **Imbalance Trade-off:** Random Forest leads overall accuracy and F1, while SVC (RBF) achieves higher macro recall on minority tiers at the cost of more false positives.
- **Deployment Choice:** **Random Forest** is the strongest baseline for general screening; pair with threshold tuning or oversampling (e.g., SMOTE) if catching rare low/high-quality bottles is critical.

---

### 📁 Files
- `wine_quality_prediction.ipynb` — Full EDA, stratified modeling, diagnostics, and comparison.