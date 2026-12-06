import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# 1. Sample Customer Dataset (Demographics + Behavior)
np.random.seed(42)
n_customers = 300

data = {
    "CustomerID": [f"CUST_{i:04d}" for i in range(1, n_customers + 1)],
    "Age": np.random.randint(18, 65, size=n_customers),
    "Gender": np.random.choice(["Male", "Female"], size=n_customers),
    "Annual_Income_k": np.round(np.random.normal(60, 25, size=n_customers).clip(15, 150), 1),
    "Spending_Score": np.random.randint(1, 100, size=n_customers),
    "Purchase_Frequency_Per_Year": np.random.randint(1, 36, size=n_customers),
}

df = pd.DataFrame(data)

# Add realistic behavioral patterns
high_value_mask = (df["Annual_Income_k"] > 75) & (df["Purchase_Frequency_Per_Year"] > 18)
df.loc[high_value_mask, "Spending_Score"] = np.random.randint(65, 99, size=high_value_mask.sum())

budget_young_mask = (df["Age"] < 30) & (df["Annual_Income_k"] < 50)
df.loc[budget_young_mask, "Spending_Score"] = np.random.randint(55, 90, size=budget_young_mask.sum())

# 2. Data Cleaning & EDA
df = df.drop_duplicates(subset=["CustomerID"]).copy()
df["Annual_Income_k"] = df["Annual_Income_k"].fillna(df["Annual_Income_k"].median())
df["Spending_Score"] = df["Spending_Score"].fillna(df["Spending_Score"].median())

print("Dataset Shape:", df.shape)
print("\nSummary Statistics:\n", df.describe())

# 3. Feature Scaling & Elbow Method
features = ["Age", "Annual_Income_k", "Spending_Score", "Purchase_Frequency_Per_Year"]
scaler = StandardScaler()
scaled_features = scaler.fit_transform(df[features])

inertia = []
k_range = range(2, 9)
for k in k_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(scaled_features)
    inertia.append(km.inertia_)

# 4. Fit K-Means Model (4 Segments)
optimal_k = 4
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
df["Cluster"] = kmeans.fit_predict(scaled_features)

cluster_summary = df.groupby("Cluster")[
    ["Age", "Annual_Income_k", "Spending_Score", "Purchase_Frequency_Per_Year"]
].mean().round(1)

print("\nCluster Profiles:\n", cluster_summary)
df.to_csv("segmented_customers.csv", index=False)

# 5. Visualization
plt.style.use("seaborn-v0_8-whitegrid")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(list(k_range), inertia, marker="o", linewidth=2)
axes[0].set_title("Elbow Method for Optimal Clusters")
axes[0].set_xlabel("Number of Clusters (k)")
axes[0].set_ylabel("Inertia (WCSS)")
axes[0].set_xticks(list(k_range))

sns.scatterplot(
    data=df,
    x="Annual_Income_k",
    y="Spending_Score",
    hue="Cluster",
    size="Purchase_Frequency_Per_Year",
    palette="viridis",
    alpha=0.8,
    ax=axes[1],
)
axes[1].set_title("Customer Segments: Income vs. Spending Score")
axes[1].set_xlabel("Annual Income ($k)")
axes[1].set_ylabel("Spending Score (1-100)")

plt.tight_layout()
plt.savefig("segmentation_dashboard.png", dpi=300)
print("\nSaved 'segmented_customers.csv' and 'segmentation_dashboard.png' successfully.")
