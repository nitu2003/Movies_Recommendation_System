import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

def recommend_movie(title,df,tfidf_matrix,top_n=5):
    if title not in df["title"].values:
        raise ValueError("Movie not found!")

    # Movie index
    idx = df[df["title"] == title].index[0]

    # Compute cosine similarity with all movies
    cos_sim = cosine_similarity(tfidf_matrix[idx], tfidf_matrix).flatten()

    # Sort and get topN except itself
    similar_idx = cos_sim.argsort()[-top_n-1:-1][::-1]

    return df.iloc[similar_idx][["title", "description"]]
