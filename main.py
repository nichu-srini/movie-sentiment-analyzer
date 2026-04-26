from src.train import load_data, extract_features, train_model, evaluate_model, save_model
from src.predict import load_model, predict_sentiment

def train():
    df = load_data()
    X_train, X_test, y_train, y_test, vectorizer = extract_features(df)
    model = train_model(X_train, y_train)
    evaluate_model(model, X_test, y_test)
    save_model(model, vectorizer)

def predict():
    model, vectorizer = load_model()
    print("\n🎬 Movie Sentiment Analyzer")
    print("Type a review and press Enter. Type 'quit' to exit.\n")

    while True:
        review = input("Enter your review: ")
        if review.lower() == "quit":
            print("Goodbye! 👋")
            break
        predict_sentiment(review, model, vectorizer)

if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "predict":
        predict()
    else:
        train()