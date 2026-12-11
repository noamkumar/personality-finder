import os
import re
import pickle
import numpy as np
import json
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import threading
import subprocess

app = FastAPI(title="Personality Predictor API")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables to hold the loaded model and vectorizer
model = None
vectorizer = None
metadata = None
is_training = False

MODEL_PATH = "model/model.pkl"
VEC_PATH = "model/vectorizer.pkl"
METADATA_PATH = "model/model_metadata.json"

def clean_text(text):
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    mbti_types = [
        'infj', 'infp', 'intj', 'intp', 'isfj', 'isfp', 'istj', 'istp',
        'enfj', 'enfp', 'entj', 'entp', 'esfj', 'esfp', 'estj', 'estp'
    ]
    types_regex = r'\b(' + '|'.join(mbti_types) + r')s?\b'
    text = re.sub(types_regex, '', text, flags=re.IGNORECASE)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def load_model_assets():
    global model, vectorizer, metadata
    if os.path.exists(MODEL_PATH) and os.path.exists(VEC_PATH):
        try:
            with open(MODEL_PATH, "rb") as f:
                model = pickle.load(f)
            with open(VEC_PATH, "rb") as f:
                vectorizer = pickle.load(f)
            print("Successfully loaded model and vectorizer.")
        except Exception as e:
            print(f"Error loading model assets: {e}")
            
    if os.path.exists(METADATA_PATH):
        try:
            with open(METADATA_PATH, "r") as f:
                metadata = json.load(f)
            print("Successfully loaded model metadata.")
        except Exception as e:
            print(f"Error loading metadata: {e}")

@app.on_event("startup")
def startup_event():
    load_model_assets()

class PredictRequest(BaseModel):
    text: str

@app.get("/api/metadata")
def get_metadata():
    if metadata is None:
        return {"status": "no_model", "message": "Model not trained yet."}
    return {
        "status": "ready",
        "accuracy": metadata.get("accuracy"),
        "precision": metadata.get("precision"),
        "recall": metadata.get("recall"),
        "f1_score": metadata.get("f1_score"),
        "stats": metadata.get("stats"),
        "top_features": metadata.get("top_features")
    }

@app.post("/api/predict")
def predict(request: PredictRequest):
    global model, vectorizer
    if model is None or vectorizer is None:
        raise HTTPException(status_code=404, detail="Model files not found. Please train the model first.")
        
    text = request.text
    if not text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty.")
        
    cleaned = clean_text(text)
    
    # 1. Predict probabilities
    X_vec = vectorizer.transform([cleaned])
    probs = model.predict_proba(X_vec)[0]
    
    introvert_prob = float(probs[0])
    extrovert_prob = float(probs[1])
    prediction = "Extrovert" if extrovert_prob > introvert_prob else "Introvert"
    
    # 2. Extract feature coefficients for highlights
    # Let's break text into words and see which words are in the vocabulary
    words = re.findall(r'\b\w+\b', text.lower())
    vocab_dict = vectorizer.vocabulary_
    
    # Get coefficients
    coefs = model.coef_[0]
    
    highlights = {}
    
    for word in set(words):
        if word in vocab_dict:
            idx = vocab_dict[word]
            coeff = float(coefs[idx])
            # Filter out insignificant coefficients
            if abs(coeff) > 0.05:
                highlights[word] = {
                    "coefficient": coeff,
                    "type": "extrovert" if coeff > 0 else "introvert"
                }
    
    # Calculate text statistics
    word_count = len(re.findall(r'\b\w+\b', text))
    sentence_count = len(re.split(r'[.!?]+', text)) - 1
    sentence_count = max(sentence_count, 1)
    avg_sentence_len = word_count / sentence_count
    
    # Simple complexity estimate: percent of words with > 6 letters
    complex_words = sum(1 for w in re.findall(r'\b\w+\b', text) if len(w) > 6)
    complexity_pct = (complex_words / word_count * 100) if word_count > 0 else 0
    
    # Exclamations count
    exclamations = text.count('!')
    
    return {
        "prediction": prediction,
        "introvert_percentage": introvert_prob * 100,
        "extrovert_percentage": extrovert_prob * 100,
        "highlights": highlights,
        "metrics": {
            "word_count": word_count,
            "sentence_count": sentence_count,
            "avg_sentence_len": avg_sentence_len,
            "complexity_pct": complexity_pct,
            "exclamations": exclamations
        }
    }

def run_retrain():
    global is_training
    try:
        print("Starting background training...")
        subprocess.run(["python", "train.py"], check=True)
        print("Background training completed. Reloading assets...")
        load_model_assets()
    except Exception as e:
        print(f"Error training model: {e}")
    finally:
        is_training = False

@app.post("/api/retrain")
def retrain():
    global is_training
    if is_training:
        return {"status": "running", "message": "Model training is already in progress."}
        
    is_training = True
    thread = threading.Thread(target=run_retrain)
    thread.start()
    return {"status": "started", "message": "Model training started in the background."}

@app.get("/api/training_status")
def training_status():
    global is_training
    return {"is_training": is_training}

# Mount static files (HTML, CSS, JS) at the root
# Check if the static folder exists first
os.makedirs("static", exist_ok=True)
app.mount("/", StaticFiles(directory="static", html=True), name="static")
