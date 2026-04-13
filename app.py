import pandas as pd
import numpy as np

from flask import Flask, request, jsonify, send_file

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity

#app
app = Flask(__name__)
#load data
df = pd.read_csv("pandas.csv")

df = df.dropna()
df = df.drop_duplicates(subset=['track_name'])
df = df.sample(3000, random_state=42).reset_index(drop=True)

df['track_name_lower'] = df['track_name'].str.lower()
#features
features = df.select_dtypes(include=[np.number])

scaler = StandardScaler()
scaled_features = scaler.fit_transform(features)
#clustering
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
df['cluster'] = kmeans.fit_predict(scaled_features)
#similarity
similarity = cosine_similarity(scaled_features)
#recommand system
def recommend_songs(song_name):
    if not song_name:
        return None

    song_name = song_name.lower().strip()

    matches = df[df['track_name_lower'].str.contains(song_name)]

    if matches.empty:
        return None

    index = matches.index[0]

    sim_scores = list(enumerate(similarity[index]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

    recommendations = []

    for i, score in sim_scores[1:]:
        recommendations.append({
            "track": df.iloc[i]['track_name'],
            "score": round(float(score), 3),
            "cluster": int(df.iloc[i]['cluster'])
        })

        if len(recommendations) == 10:
            break

    return recommendations
#routs
@app.route('/')
def home():
    return send_file("index.html")

@app.route('/recommend', methods=['GET'])
def recommend():
    song = request.args.get('song')

    results = recommend_songs(song)

    if results is None:
        return jsonify({
            "status": "error",
            "message": "Song not found"
        })

    return jsonify({
        "status": "success",
        "input_song": song,
        "recommendations": results
    })
#run
if __name__ == '__main__':
    print("Server running at http://127.0.0.1:5000")
import os

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)