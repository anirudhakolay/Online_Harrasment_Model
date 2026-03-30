import joblib
import re
import os

# Load model and vectorizer
# Resolve paths to handle running from different directories
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, 'model.joblib')
vectorizer_path = os.path.join(BASE_DIR, 'vectorizer.joblib')

model = joblib.load(model_path)
vectorizer = joblib.load(vectorizer_path)

def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)  # URLs
    text = re.sub(r'@\w+', '', text)  # Mentions
    text = re.sub(r'#\w+', '', text)  # Hashtags
    text = re.sub(r'[^\w\s]', '', text)  # Punctuation
    text = re.sub(r'\s+', ' ', text).strip()  # Extra whitespace
    return text

def predict(input_text):
    cleaned = clean_text(input_text)
    if not cleaned:
        return "Normal"
    
    tfidf = vectorizer.transform([cleaned])
    prediction = model.predict(tfidf)[0]
    
    return "Harassment" if prediction == 1 else "Normal"

if __name__ == "__main__":
    test_texts = [
        "I hope you have a great day!",
        "You are so stupid and useless, get off the internet.",
        "The weather is nice today.",
        "Go back to where you came from, you don't belong here."
    ]
    
    for text in test_texts:
        print(f"Input: {text}")
        print(f"Prediction: {predict(text)}\n")
