import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

iris = load_iris()
X = iris.data
y = iris.target
feature_names = iris.feature_names

df = pd.DataFrame(X, columns=feature_names)

df["Actual Species"] = y

print("="*60)
print("First Five Rows")
print("="*60)
print(df.head())

print("\n")

print("="*60)
print("Dataset Information")
print("="*60)
print(df.info())

print("\n")

print("="*60)
print("Statistical Summary")
print("="*60)
print(df.describe())

print("\nMissing Values\n")
print(df.isnull().sum())

sns.pairplot(
    df,
    hue="Actual Species",
    palette="Set1"
)

plt.show()

plt.figure(figsize=(8,6))

sns.heatmap(
    df.iloc[:,:4].corr(),
    annot=True,
    cmap="coolwarm"
)

plt.title("Correlation Matrix")
plt.show()

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

print("\nScaled Data Shape:", X_scaled.shape)

wcss = []

for i in range(1,11):

    kmeans = KMeans(
        n_clusters=i,
        random_state=42,
        n_init=10
    )

    kmeans.fit(X_scaled)

    wcss.append(kmeans.inertia_)

plt.figure(figsize=(8,5))
plt.plot(
    range(1,11),
    wcss,
    marker='o'
)

plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.grid(True)

plt.show()

kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

clusters = kmeans.fit_predict(X_scaled)

df["Cluster"] = clusters

print("\nCluster Centers (Scaled Data)\n")

print(kmeans.cluster_centers_)

score = silhouette_score(
    X_scaled,
    clusters
)

print("\nSilhouette Score =", score)

plt.figure(figsize=(8,6))

plt.scatter(
    X_scaled[:,2],
    X_scaled[:,3],
    c=clusters,
    cmap="viridis",
    s=60
)

plt.scatter(
    kmeans.cluster_centers_[:,2],
kmeans.cluster_centers_[:,3],
    c='red',
    marker='X',
    s=250
)

plt.title("K-Means Clustering")

plt.xlabel("Petal Length (Scaled)")
plt.ylabel("Petal Width (Scaled)")

plt.show()

print("\nActual Species vs Cluster\n")

comparison = pd.crosstab(
    df["Actual Species"],
    df["Cluster"]
)

print(comparison)

print("\nCluster Counts\n")
print(df["Cluster"].value_counts())

print("\nFinal Dataset\n")

print(df.head(20))

print("\nCluster Means\n")

print(df.groupby("Cluster").mean(numeric_only=True))