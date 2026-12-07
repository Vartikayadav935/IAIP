import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

# 1. Load the dataset
df = pd.read_csv("customer_segmentation.csv")

# 2. Basic data inspection and cleaning
print("First five rows:")
print(df.head())
print("\nDataset information:")
print(df.info())
print("\nMissing values:")
print(df.isnull().sum())
print("\nDuplicate rows:", df.duplicated().sum())

# Remove duplicate rows and rows missing required segmentation fields
df = df.drop_duplicates()
features = ["Annual Income (k$)", "Spending Score (1-100)"]
df = df.dropna(subset=features).copy()

# 3. Select features and scale them
X = df[features]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4. Elbow method to help choose the number of clusters
inertia = []
k_values = range(2, 11)

for k in k_values:
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    model.fit(X_scaled)
    inertia.append(model.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(list(k_values), inertia, marker="o")
plt.title("Elbow Method for Optimal K")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("WCSS / Inertia")
plt.xticks(list(k_values))
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("elbow_method.png", dpi=300)

# 5. Train the final K-Means model
# Five clusters are used as a practical starting point; review the elbow plot.
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
df["Cluster"] = kmeans.fit_predict(X_scaled)

# 6. Evaluate clustering quality
score = silhouette_score(X_scaled, df["Cluster"])
print(f"\nSilhouette Score: {score:.3f}")

# 7. Visualize customer segments
plt.figure(figsize=(9, 6))
sns.scatterplot(
    data=df,
    x="Annual Income (k$)",
    y="Spending Score (1-100)",
    hue="Cluster",
    palette="Set2",
    s=75
)
plt.title("Customer Segmentation using K-Means")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.legend(title="Customer Cluster")
plt.tight_layout()
plt.savefig("customer_segments.png", dpi=300)


# 8. Analyze each customer segment
summary = df.groupby("Cluster").agg(
    Customer_Count=("CustomerID", "count"),
    Average_Age=("Age", "mean"),
    Average_Annual_Income=("Annual Income (k$)", "mean"),
    Average_Spending_Score=("Spending Score (1-100)", "mean")
).round(2)

summary["Customer_Percentage"] = (
    summary["Customer_Count"] / len(df) * 100
).round(2)

print("\nCustomer Segment Summary:")
print(summary)

# 9. Optional: visualize clusters in two dimensions using PCA
pca = PCA(n_components=2, random_state=42)
pca_data = pca.fit_transform(X_scaled)
df["PCA1"] = pca_data[:, 0]
df["PCA2"] = pca_data[:, 1]

plt.figure(figsize=(9, 6))
sns.scatterplot(
    data=df, x="PCA1", y="PCA2",
    hue="Cluster", palette="Set2", s=75
)
plt.title("Customer Segments - PCA View")
plt.tight_layout()
plt.savefig("customer_segments_pca.png", dpi=300)
plt.show()

# 10. Export customer-level cluster assignments
df.to_csv("customer_segmentation_with_clusters.csv", index=False)
summary.to_csv("customer_segment_summary.csv")

print("\nFiles created:")
print("- elbow_method.png")
print("- customer_segments.png")
print("- customer_segments_pca.png")
print("- customer_segmentation_with_clusters.csv")
print("- customer_segment_summary.csv")
