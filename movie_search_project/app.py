import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import time
import os
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__, static_folder="static")
CORS(app)

df, vectorizer, tfidf_matrix = [None]*3

def load_dataset(file_path, max_feats=3000):
    global df, vectorizer, tfidf_matrix
    df = pd.read_csv(file_path).fillna("Unknown")
    # Weighting titles and actors
    df["search_content"] = ((df["title"].astype(str) + " ") * 2 + 
                            (df["actors"].astype(str) + " ") * 3 + 
                            df["genre"].astype(str)).str.lower()
    
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=max_feats)
    tfidf_matrix = vectorizer.fit_transform(df["search_content"])

@app.route("/")
def index(): return send_from_directory(app.static_folder, "index.html")

@app.route("/upload", methods=["POST"])
def upload():
    file = request.files["file"]
    file.save("dataset.csv")
    load_dataset("dataset.csv")
    return jsonify({"status": "ok"})

@app.route("/search", methods=["POST"])
def search():
    data = request.json
    query = data.get("query", "").lower()
    # Sliders from the UI
    threshold = float(data.get("threshold", 0.1)) 
    max_feats = int(data.get("features", 3000))

    # Re-run vectorizer if features changed (Research Experiment)
    global vectorizer, tfidf_matrix
    if max_feats != vectorizer.max_features:
        load_dataset("dataset.csv", max_feats=max_feats)

    # 1. BRUTE FORCE
    start_bf = time.time()
    bf_res = df[df["search_content"].str.contains(query, regex=False)]
    bf_time = time.time() - start_bf

    # 2. ADVANCED SEMANTIC (Using the Threshold slider)
    start_adv = time.time()
    q_vec = vectorizer.transform([query])
    similarities = (tfidf_matrix @ q_vec.T).toarray().flatten()
    
    # Use the 'Amplifier' Threshold to filter results
    candidate_indices = np.where(similarities >= (threshold / 100))[0]
    adv_time = time.time() - start_adv

    adv_data = []
    if len(candidate_indices) > 0:
        top_indices = candidate_indices[similarities[candidate_indices].argsort()[-10:][::-1]]
        for idx in top_indices:
            adv_data.append({
                "title": df.iloc[idx]["title"],
                "genre": df.iloc[idx]["genre"],
                "actors": df.iloc[idx]["actors"],
                "score": round(float(similarities[idx] * 100), 1)
            })

    plt.figure(figsize=(6, 4))
    plt.bar(["Brute Force", "Advanced"], [bf_time, adv_time], color=['#FF5733', '#2ECC71'])
    plt.savefig("static/experiment.png")
    plt.close()

    return jsonify({
        "status": "ok",
        "results": {
            "Brute Force": {"count": len(bf_res), "time": bf_time, "data": bf_res[["title", "genre", "actors"]].head(10).to_dict(orient="records")},
            "Advanced": {"count": len(candidate_indices), "time": adv_time, "data": adv_data}
        },
        "graph": "/static/experiment.png"
    })

if __name__ == "__main__":
    app.run(debug=True)