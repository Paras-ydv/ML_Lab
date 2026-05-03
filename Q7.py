import numpy as np
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Dataset (same as your notebook)
X = np.array([
    [1,2], [2,3], [5,4],
    [8,7], [9,8], [10,9],
    [15,16], [16,17], [17,18]
])

silhouette_scores = []

# Try different K values
k_range = range(2, 9)

for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    
    labels = kmeans.fit_predict(X)
    
    score = silhouette_score(X, labels)
    silhouette_scores.append(score)
    
    print(f"K = {k}, Silhouette Score = {round(score,4)}")

# Plot graph
plt.plot(k_range, silhouette_scores, marker='o')
plt.title("Silhouette Score Method")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Score")
plt.grid(True)
plt.show()