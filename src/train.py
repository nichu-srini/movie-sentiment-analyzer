import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from src.preprocess import clean_text
import pickle
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

def train_model(X_train, y_train):
    print("Training model... ⏳")
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    print("Training done! ✅")
    return model

def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    print(f"\nAccuracy: {accuracy * 100:.2f}%")
    print("\nDetailed Repot:")
    print(classification_report(y_test, predictions, target_names=["Negative", "Positive"]))

def save_model(model, vectorizer):
    with open("model/sentiment_model.pkl", "wb") as f:
        pickle.dump(model, f)
    with open("model/vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)
    print("Model saved to model/ folder ✅")


def load_data():
    df = pd.read_csv("data/IMDB Dataset.csv")
    print("Cleaning reviews... this takes a minute ⏳")
    df["cleaned"] = df["review"].apply(clean_text)
    return df

def extract_features(df):
    # Convert sentiment to numbers: positive=1, negative=0
    df["label"] = df["sentiment"].map({"positive": 1, "negative": 0})

    # Split into train and test
    X_train, X_test, y_train, y_test = train_test_split(
        df["cleaned"],
        df["label"],
        test_size=0.2,
        random_state=42
    )

    # Apply TF-IDF
    vectorizer = TfidfVectorizer(max_features=5000)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    return X_train_tfidf, X_test_tfidf, y_train, y_test, vectorizer