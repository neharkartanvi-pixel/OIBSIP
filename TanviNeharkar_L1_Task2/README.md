# 🛒 Customer Segmentation Analysis — RFM & K-Means

> **Oasis Infobyte (OIBSIP)** · Level 1, Task 2 · Data Science Internship

Segmenting e-commerce customers by **Recency, Frequency, and Monetary (RFM)** behavior using `log1p`, `StandardScaler`, and **K-Means (`K = 4`)** on `data.csv`.

---

### 📌 Overview
- **Clean Dataset:** 392,692 rows, 4,338 unique customers, 18,532 invoices (duplicates, missing `CustomerID`, and non-positive `Quantity`/`UnitPrice` removed)
- **Clustering Setup:** `log1p(RFM)` + `StandardScaler` + `KMeans(n_clusters=4, n_init=20, random_state=42)` (silhouette: `0.3373`)
- **Stack:** Python · pandas · NumPy · scikit-learn · Matplotlib · Seaborn

---

### 📊 Segment Summary

| Cluster | Segment | Customers | Avg Recency | Avg Frequency | Avg CLV | Revenue Share |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 3 | Champions / VIPs | 709 | 12.08d | 13.79 | 8,112.93 | **64.72%** |
| 1 | Loyal / Growth | 1,173 | 70.13d | 4.11 | 1,804.82 | 23.82% |
| 2 | Recent / Promising | 839 | 18.21d | 2.14 | 543.06 | 5.13% |
| 0 | Hibernating / At-Risk | 1,617 | 182.63d | 1.32 | 347.85 | 6.33% |

---

### 💡 Key Actions
- **Champions:** VIP perks, early access, referral rewards.
- **Loyal / Growth:** Bundles, multi-buy tiers, cross-sells.
- **Recent / Promising:** Second-order lifecycle nudges.
- **Hibernating / At-Risk:** Low-cost win-back digests; suppress excess ad spend.

---

### 📁 Files
- `customer_segmentation.ipynb` — Cleaning, RFM engineering, Elbow/Silhouette selection, cluster profiling, and plots.