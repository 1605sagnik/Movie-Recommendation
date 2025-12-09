from flask import Flask, render_template, request
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re

app = Flask(__name__)

# ==============================
# 1️⃣ LOAD AND PREPARE DATA
# ==============================
df = pd.read_csv("Data for repository.csv")

# Normalize column names
df.columns = df.columns.str.strip().str.lower()

# Check key features (adjust these if your dataset uses different names)
possible_columns = ["movie_name", "title", "genre", "director", "lead_star", "music_director"]
for col in possible_columns:
    if col not in df.columns:
        df[col] = ""

# Combine relevant metadata
def clean_text(text):
    if isinstance(text, str):
        return re.sub(r'[^a-zA-Z0-9\s]', '', text.lower())
    return ""

df["combined"] = (
    df["genre"].apply(clean_text) + " " +
    df["director"].apply(clean_text) + " " +
    df["lead_star"].apply(clean_text) + " " +
    df["music_director"].apply(clean_text)
)

# Vectorize metadata
vectorizer = TfidfVectorizer(stop_words='english')
tfidf_matrix = vectorizer.fit_transform(df["combined"])

# Compute cosine similarity
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

# ==============================
# 2️⃣ RECOMMENDER FUNCTION
# ==============================
def recommend_movies(search_query, top_n=10):
    """Search movies based on genre, director, or lead star"""
    query = clean_text(search_query)
    query_vec = vectorizer.transform([query])
    similarity_scores = cosine_similarity(query_vec, tfidf_matrix).flatten()
    indices = np.argsort(similarity_scores)[::-1][:top_n]
    
    results = df.iloc[indices][["movie_name", "genre", "director", "lead_star", "music_director"]]
    return results.to_dict(orient="records")

# ==============================
# 3️⃣ ROUTES
# ==============================

@app.route('/')
def home():
    return render_template('home.html', title="CineScope | Home")

@app.route('/about')
def about():
    return render_template('about.html', title="About CineScope")

@app.route('/services', methods=['GET', 'POST'])
def services():
    results = []
    query = ""
    if request.method == 'POST':
        query = request.form.get("search_query", "")
        if query:
            results = recommend_movies(query)
    return render_template('services.html', title="Our Services", results=results, query=query)

@app.route('/contact')
def contact():
    return render_template('contact.html', title="Contact Us")

# ==============================
# 4️⃣ MAIN ENTRY
# ==============================
if __name__ == '__main__':
    app.run(debug=True)
