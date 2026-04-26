import pickle
from src.preprocess import clean_text

def load_model():
    with open("model/sentiment_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("model/vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)
    return model, vectorizer

def predict_sentiment(review, model, vectorizer):
    cleaned = clean_text(review)
    vectorized = vectorizer.transform([cleaned])
    prediction = model.predict(vectorized)[0]
    confidence = model.predict_proba(vectorized)[0]

    label = "Positive 😊" if prediction == 1 else "Negative 😞"
    score = confidence[1] if prediction == 1 else confidence[0]

    print(f"\nReview: {review}")
    print(f"Sentiment: {label}")
    print(f"Confidence: {score * 100:.2f}%")