import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris,load_diabetes,load_wine
import pandas as pd

iris = load_wine()
x = iris.data
feature_names = iris.feature_names
print(feature_names
      )
def kmeans(x,k):
    centroids = x[np.random.choice(x.shape[0],k,replace=False)]
    for _ in range(100):
        distances = np.linalg.norm(x[:,None]-centroids,axis=2)
        labels = np.argmin(distances,axis=1)
        centroids = np.array([x[labels == i].mean(axis =0) for i in range(k)])

    return centroids,labels

k=3
centroids,labels = kmeans(x,k)
print(centroids)
print("Centroids (Cluster Means) formatted as a table:")
# Create a DataFrame where columns are feature names and rows are clusters
centroids_df = pd.DataFrame(centroids, columns=feature_names)
centroids_df.index.name = 'Cluster ID'
print(centroids_df.round(2)) # Rounding for better readability

colors = ['r','g','b','c','m','y']

for i in range(k):
    plt.scatter(x[labels==i,0],x[labels == i,1],c=colors[i],label=f'Cluster{i+1}')

plt.scatter(centroids[:,0],centroids[:,1],marker='x',c='black',label = 'Centroids')
plt.title('K-Means Clustering on wine Dataset') 
plt.xlabel(iris.feature_names[0])
plt.ylabel(iris.feature_names[1]) 
plt.legend() 
plt.show()