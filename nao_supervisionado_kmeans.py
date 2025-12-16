from sklearn.cluster import KMeans
from sklearn.datasets import load_iris
import numpy as np

dados = load_iris()
X = dados.data

kmeans = KMeans(n_clusters=3, random_state=42)
kmeans.fit(X)

print("Centroides dos clusters:")
print(kmeans.cluster_centers_)

exemplo = np.array([[6.0, 3.0, 5.0, 1.5]])
cluster = kmeans.predict(exemplo)
print("Cluster atribuído:", cluster[0])