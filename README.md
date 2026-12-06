# Customer Segmentation Project

## Overview
This project segments customers based on demographic attributes (**Age**, **Gender**) and behavioral metrics (**Annual Income**, **Spending Score**, **Purchase Frequency**) using **K-Means Clustering**.

## Workflow
1. **Data Preparation & Cleaning:** Created and cleaned a 300-customer dataset by removing duplicates and handling missing values.
2. **Exploratory Data Analysis (EDA):** Checked distributions and summary statistics across demographics and spending behavior.
3. **Feature Scaling & Elbow Method:** Standardized numerical columns using `StandardScaler` and identified optimal clusters (`k = 4`) via the Elbow Method.
4. **Customer Segmentation:** Applied **K-Means Clustering** to group customers into actionable business segments.

## Key Segments & Business Insights
- **High-Value Loyalists:** High income, high spending score, and frequent buyers — target with VIP perks and loyalty rewards.
- **Active Value Buyers:** Moderate income with strong engagement — target with bundle offers and seasonal discounts.
- **High-Potential Selective Buyers:** High income but lower spending score — target with personalized product recommendations.
- **Budget / Occasional Shoppers:** Lower spending frequency — target with flash sales and value packs.

## How to Run
```bash
pip install numpy pandas matplotlib seaborn scikit-learn
python customer_segmentation.py
```
