import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# load data
df = pd.read_csv("pandas.csv")

df = df.dropna()
df = df.drop_duplicates(subset=['track_name'])
df = df.sample(3000, random_state=42).reset_index(drop=True)

#info
print(df.info())
print(df.describe())
#distribution plots
df.select_dtypes(include=[np.number]).hist(figsize=(15,10))
plt.suptitle("Feature Distributions")
plt.show()
#correlation matrix
plt.figure(figsize=(12,8))
sns.heatmap(df.select_dtypes(include=[np.number]).corr(),
            annot=True,
            cmap="coolwarm")
plt.title("Correlation Matrix")
plt.show()
#genere analytics
if 'playlist_genre' in df.columns:
    plt.figure(figsize=(10,5))
    sns.countplot(x='playlist_genre', data=df)
    plt.title("Playlist Genre Distribution")
    plt.xticks(rotation=45)
    plt.show()
#playlist name analysis 
if 'playlist_name' in df.columns:
    plt.figure(figsize=(12,5))
    sns.countplot(x='playlist_name', data=df)
    plt.title("Playlist Name Distribution")
    plt.xticks(rotation=90)
    plt.show()
#clustering
features = df.select_dtypes(include=[np.number])

scaler = StandardScaler()
scaled = scaler.fit_transform(features)

kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
clusters = kmeans.fit_predict(scaled)
#pca visualization
pca = PCA(n_components=2)
reduced = pca.fit_transform(scaled)

plt.figure(figsize=(8,6))
plt.scatter(reduced[:,0], reduced[:,1], c=clusters, cmap='viridis')
plt.title("Music Clusters Visualization (PCA)")
plt.xlabel("PCA 1")
plt.ylabel("PCA 2")
plt.show()