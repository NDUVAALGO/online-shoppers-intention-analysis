# 🛒 Online Shoppers Purchasing Intention Prediction

An end-to-end Machine Learning pipeline and Exploratory Data Analysis (EDA) project predicting whether an e-commerce website visitor will complete a purchase (`Revenue`) based on real-time session metrics and behavioral browsing patterns.

---

## 📊 Project Overview
Understanding user intent in e-commerce is critical for optimizing conversion rates, reducing cart abandonment, and tailoring targeted marketing campaigns. This project processes session-level user behavior from an online retailer, cleans structural duplicates, maps seasonal shopping trends, and builds an optimized Random Forest classifier to predict purchase intent with high accuracy.

* **Dataset Size:** 12,205 unique sessions (after cleaning 125 duplicate rows).
* **Target Variable:** `Revenue` (Binary classification: `True` for purchase completion, `False` for bounce/exit without purchase).
* **Class Imbalance:** ~15.6% positive class conversion rate.

---

## 📂 Data Source
This project uses the **Online Shoppers Purchasing Intention Dataset** https://www.kaggle.com/datasets/billcampos/online-shoppers.

Both the raw and cleaned CSV files are included in this repo under `data/`, so no manual download is required to run the notebook.

---

## 🔍 Exploratory Findings & Visual Insights
* **The Power of `PageValues`:** Identified as the single strongest predictive feature of customer intent. Sessions resulting in a purchase exhibit drastically higher average page values (~27.26) compared to non-converting sessions (~2.0).
* **Seasonal Surges:** Conversion rates shift dramatically throughout the year. Late-year shopping events drive massive spikes, with **November** peaking at over a 25% conversion rate.
* **Engagement Patterns:** Users spend the vast majority of session time exploring product-related pages (averaging ~32 pages per session), highlighting that product discovery is the core driver of site activity.

---

## 🚀 Key Features & Workflow
1. **Data Cleaning & Preprocessing:** 
   * Removed duplicate session entries.
   * Built a robust scikit-learn `Pipeline` utilizing `ColumnTransformer` for feature scaling (`StandardScaler`) and categorical encoding (`OneHotEncoder`) to completely prevent data leakage.
2. **Exploratory Data Analysis (EDA):**
   * Uncovered heavy seasonal traffic and conversion patterns across months.
   * Analyzed statistical correlations among duration metrics, bounce rates, and exit rates.
3. **Machine Learning Model & Tuning:**
   * Trained a **Random Forest Classifier** utilizing `class_weight='balanced'` to effectively handle class imbalance.
   * Performed hyperparameter tuning using `GridSearchCV` (`n_estimators=200`, `max_depth=None`, `min_samples_split=5`).

---

## 📈 Model Performance
* **Accuracy:** 90.0%
* **ROC-AUC Score:** **0.927** (Demonstrating strong discriminative power between buyers and non-buyers)
* **F1-Score (Minority Class / Buyers):** 0.66

---

## 🛠️ Tech Stack
* **Language:** Python 3.x
* **Libraries:** 
  * `pandas`, `numpy` (Data manipulation & cleaning)
  * `scikit-learn` (Machine learning pipelines, preprocessing, modeling, evaluation)
  * `matplotlib`, `seaborn` (Data visualization)

---

## ⚙️ How to Run the Code

1. **Clone the repository:**
   ```bash
   git clone https://github.com/NDUVAALGO/online-shoppers-intention.git
   cd online-shoppers-intention
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Launch the notebook:**
   ```bash
   jupyter notebook analysis.ipynb
   ```

The notebook reads the dataset directly from `data/online_shoppers_intention_cleaned.csv`, so it will run end-to-end with no path changes needed.