import os
import re
import json
import pickle
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

def clean_text(text):
    # Remove URLs
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    # Remove MBTI personality types (both uppercase and lowercase, and plurals)
    mbti_types = [
        'infj', 'infp', 'intj', 'intp', 'isfj', 'isfp', 'istj', 'istp',
        'enfj', 'enfp', 'entj', 'entp', 'esfj', 'esfp', 'estj', 'estp'
    ]
    # Build regex to match types as words, e.g., \binfj\b or \binfjs\b
    types_regex = r'\b(' + '|'.join(mbti_types) + r')s?\b'
    text = re.sub(types_regex, '', text, flags=re.IGNORECASE)
    # Remove excess whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def train_model():
    data_path = os.path.join("data", "mbti_1.csv")
    model_dir = "model"
    
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)
        
    if not os.path.exists(data_path):
        print(f"Error: Dataset not found at {data_path}. Please run download_data.py first.")
        return
        
    print("Loading dataset...")
    df = pd.read_csv(data_path)
    
    # 0 = Introvert (I), 1 = Extrovert (E)
    df['is_extrovert'] = df['type'].apply(lambda t: 1 if t[0] == 'E' else 0)
    
    # Check balance
    introvert_count = int((df['is_extrovert'] == 0).sum())
    extrovert_count = int((df['is_extrovert'] == 1).sum())
    print(f"Dataset stats - Introverts: {introvert_count}, Extroverts: {extrovert_count}")
    
    print("Preprocessing text (removing URLs and type mentions)...")
    # In MBTI dataset, posts are separated by '|||'. We replace them with a space
    df['clean_posts'] = df['posts'].apply(lambda x: clean_text(x.replace('|||', ' ')))
    
    print("Splitting into train and test sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        df['clean_posts'], df['is_extrovert'], test_size=0.2, random_state=42, stratify=df['is_extrovert']
    )
    
    print("Vectorizing text with TF-IDF...")
    vectorizer = TfidfVectorizer(max_features=5000, stop_words='english', ngram_range=(1, 2))
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    
    print("Training Logistic Regression model...")
    # Use class_weight='balanced' since the dataset is highly imbalanced towards Introverts (~77% I, ~23% E)
    model = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)
    model.fit(X_train_vec, y_train)
    
    print("Evaluating model...")
    y_pred = model.predict(X_test_vec)
    accuracy = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='binary')
    
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")
    
    # Save vectorizer and model
    vec_path = os.path.join(model_dir, "vectorizer.pkl")
    model_path = os.path.join(model_dir, "model.pkl")
    
    with open(vec_path, "wb") as f:
        pickle.dump(vectorizer, f)
    with open(model_path, "wb") as f:
        pickle.dump(model, f)
        
    print(f"Saved model and vectorizer to {model_dir}/")
    
    # Get top predictive words
    feature_names = vectorizer.get_feature_names_out()
    coefficients = model.coef_[0]
    
    # Sort features by coefficient
    # Positive coefficients correspond to Extrovert, negative to Introvert
    sorted_indices = np.argsort(coefficients)
    
    top_introvert_indices = sorted_indices[:50]
    top_extrovert_indices = sorted_indices[-50:][::-1]
    
    top_introvert = [
        {"word": str(feature_names[i]), "coefficient": float(coefficients[i])}
        for i in top_introvert_indices
    ]
    top_extrovert = [
        {"word": str(feature_names[i]), "coefficient": float(coefficients[i])}
        for i in top_extrovert_indices
    ]
    
    # Save metadata for UI
    metadata = {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "stats": {
            "total_samples": len(df),
            "introverts": introvert_count,
            "extroverts": extrovert_count
        },
        "top_features": {
            "introvert": top_introvert,
            "extrovert": top_extrovert
        }
    }
    
    metadata_path = os.path.join(model_dir, "model_metadata.json")
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=4)
        
    print(f"Saved metadata to {metadata_path}")
    print("Training process finished successfully!")

if __name__ == "__main__":
    train_model()
