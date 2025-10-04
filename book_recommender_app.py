# book_recommender_app.py

import pandas as pd
import re
import nltk
import streamlit as st
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Download NLTK resources
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

# Setup
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

# Text preprocessing function
def clean_text(text):
    text = re.sub('http\S+', '', text)  # Remove URLs
    text = re.sub('[^a-zA-Z]', ' ', text)  # Remove non-alphabetic characters
    text = text.lower()  # Lowercase
    tokens = word_tokenize(text)  # Tokenize
    tokens = [word for word in tokens if word not in stop_words]  # Remove stopwords
    tokens = [lemmatizer.lemmatize(word, pos='v') for word in tokens]  # Lemmatize
    tokens = [word for word in tokens if len(word) > 2]  # Remove short words
    return ' '.join(tokens)

# Load dataset
@st.cache_data
def load_data():
    df = pd.read_csv("C:/Users/Ragu/book_bot/Audible_Catlog_Advanced_Features.csv")  # Replace with your actual file
    df = df[['Book Name', 'Description']].dropna()
    df['CleanDescription'] = df['Description'].apply(clean_text)
    return df

df = load_data()


# TF-IDF vectorization
tfidf = TfidfVectorizer(max_features=1000)
tfidf_matrix = tfidf.fit_transform(df['CleanDescription'])

# Cosine similarity
cos_sim = cosine_similarity(tfidf_matrix)

# Recommendation function
def recommend_books(book_name, top_n=5):
    if book_name not in df['Book Name'].values:
        return ["Book not found."]
    
    idx = df[df['Book Name'] == book_name].index[0]
    scores = list(enumerate(cos_sim[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)[1:top_n+1]
    recommended = [df.iloc[i[0]]['Book Name'] for i in scores]
    return recommended

# Streamlit UI
st.title("📚 Book Recommendation System")
st.write("Select a book to get similar recommendations based on its description.")

book_list = df['Book Name'].tolist()
selected_book = st.selectbox("Choose a book", book_list)

if st.button("Recommend"):
    st.subheader("You might also like:")
    for book in recommend_books(selected_book):
        st.write(f"✅ {book}")