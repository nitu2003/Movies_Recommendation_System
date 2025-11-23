import pandas as pd 
from sklearn.feature_extraction.text import TfidfVectorizer

def load_movies(path ="data/movies.csv"):
    return pd.read_csv(path)

def preprocess_movies(df):
    df = df.copy()

    #fill empty descriptions

    df["description "] = df["description"].fillna("")

    #convert text TF-IDF Vectors

    tfidf = TfidfVectorizer(stop_words="english")
    tfidf_matrix = tfidf.fit_transform(df["description"])

    return df,tfidf_matrix,tfidf