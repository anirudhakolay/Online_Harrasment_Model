# Assignment 2: Binary Harassment Detection (Text) - Report

## Dataset Source
- The dataset used is the "Cyberbullying Classification Dataset" from Kaggle (`cyberbullying_tweets.csv`).
- It contains ~48,000 tweets categorized into: `religion`, `age`, `gender`, `ethnicity`, `other_cyberbullying`, and `not_cyberbullying`.

## Collection & Filtering
- A balanced subset of **5,000 samples** was collected to improve model robustness and capture "natural tone" in conversations.
- 2,500 samples were taken from the `not_cyberbullying` category (labeled as **Normal**).
- 2,500 samples were taken from the five harassment categories (labeled as **Harassment**).

## Preprocessing
- **Lowercasing**: All text converted to lowercase.
- **Noise Removal**: Mentions (`@user`), hashtags (`#tag`), and URLs were removed.
- **Punctuation & Whitespace**: Punctuation was stripped, and extra whitespace normalized.
- **Empty Entry Filtering**: After cleaning, empty entries were removed, leaving **4,946 samples**.

## Model Implementation
- **Vectorization**: TF-IDF with a maximum of **2,500 features** and **n-grams (1, 2)** to capture contextual phrases.
- **Model Choice**: Logistic Regression with `max_iter=1000`.
- **Streamlit App**: A functional web interface (`app.py`) was created to allow real-time user input and prediction.

## Results
- **Accuracy**: **0.83** (Significant improvement from 0.60 with larger data).
- **Inference**: Fast and robust across various "natural tone" inputs.

## Key Decisions
- **Feature Scaling**: Increased TF-IDF features and added n-grams to better understand sarcasm and multi-word insults.
- **Deployment**: Streamlit was chosen for its rapid prototyping capabilities, providing a clean UI for testing.

## Future Improvements
- **Larger Dataset**: Increasing the training set from 150 to 5,000+ samples.
- **Fine-tuning DistilBERT**: Once more data is available, fine-tuning a small pretrained transformer would provide better semantic understanding.
- **Stemming/Lemmatization**: Reducing words to their root forms to improve vectorization.
