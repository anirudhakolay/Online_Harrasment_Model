import streamlit as st
import joblib
import re
import os
import torch
from transformers import pipeline

# Set page config
st.set_page_config(page_title="SafeGuard Chat AI", page_icon="🛡️")

st.title("🛡️ SafeGuard Live Moderation")
st.markdown("Advanced AI-driven moderation to ensure a safe environment for minors.")

# --- Robust Model Loading ---
@st.cache_resource
def load_toxic_pipeline():
    """Loads the transformer model for toxicity detection."""
    try:
        # Specifying framework="pt" (PyTorch) bypasses Keras/TensorFlow version issues
        classifier = pipeline(
            "text-classification", 
            model="unitary/toxic-bert", 
            tokenizer="unitary/toxic-bert",
            framework="pt",
            top_k=None
        )
        return classifier
    except Exception as e:
        st.sidebar.error(f"AI Loading Error: {e}")
        return None

@st.cache_resource
def load_fallback_model():
    """Loads the locally trained logistic regression model as a backup."""
    try:
        BASE_DIR = os.path.dirname(os.path.abspath(__file__))
        m = joblib.load(os.path.join(BASE_DIR, 'model.joblib'))
        v = joblib.load(os.path.join(BASE_DIR, 'vectorizer.joblib'))
        return m, v
    except:
        return None, None

# Initialize models
toxic_ai = load_toxic_pipeline()
lr_model, lr_vec = load_fallback_model()

def analyze_text(text):
    """Hybrid analysis: Hardcoded filters + Transformer AI + ML Fallback."""
    if not text.strip():
        return "Normal", 1.0
    
    is_harassment = False
    max_score = 0.0
    
    # --- 1. MINOR-SAFETY FILTERS (Heuristic Layer) ---
    # Catches common insults that might be scored low by adult-trained AI
    bad_words = [
        r'\bloser\b', r'\bidiot\b', r'\bstupid\b', r'\bshut up\b', r'\bugly\b', 
        r'\bpervert\b', r'\bbitch\b', r'\basshole\b', r'\bfreak\b', r'\bnobody\b'
    ]
    pattern = re.compile('|'.join(bad_words), re.IGNORECASE)
    
    if pattern.search(text):
        is_harassment = True
        max_score = 0.98

    # --- 2. ADVANCED TRANSFORMER NLP (Primary Layer) ---
    if not is_harassment and toxic_ai:
        try:
            results = toxic_ai(text)[0]
            # toxic-bert labels indicating harassment
            danger_labels = ['toxic', 'severe_toxic', 'obscene', 'threat', 'insult', 'identity_hate']
            
            for res in results:
                if res['label'] in danger_labels:
                    if res['score'] > max_score:
                        max_score = res['score']
                    # Lower threshold for minor safety (standard is 0.5)
                    if res['score'] > 0.35:
                        is_harassment = True
        except:
            pass

    # --- 3. ML FALLBACK (Legacy Layer) ---
    if not is_harassment and lr_model and lr_vec:
        try:
            tfidf = lr_vec.transform([text.lower()])
            prob = lr_model.predict_proba(tfidf)[0][1]
            if prob > 0.5:
                is_harassment = True
                max_score = prob
        except:
            pass

    label = "Harassment" if is_harassment else "Normal"
    # Ensure confidence is never 0.0 for display
    conf = max(max_score, 0.01) if is_harassment else max(1 - max_score, 0.01)
    
    return label, conf

# --- Live Chat UI ---
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Sidebar Metrics
st.sidebar.header("🛡️ SafeGuard Stats")
flags = sum(1 for m in st.session_state.chat_history if m["label"] == "Harassment")
st.sidebar.metric("Messages Scanned", len(st.session_state.chat_history))
st.sidebar.metric("Flags Detected", flags)

if st.sidebar.button("Reset Conversation"):
    st.session_state.chat_history = []
    st.rerun()

# Display Chat History
for msg in st.session_state.chat_history:
    with st.chat_message("user"):
        st.write(msg["content"])
        if msg["label"] == "Harassment":
            st.error(f"🚨 **Harassment Detected** (Confidence: {msg['confidence']:.2f})")
        else:
            st.success(f"✅ **Safe Content** (Confidence: {msg['confidence']:.2f})")

# User Input
if prompt := st.chat_input("Type your message here..."):
    label, conf = analyze_text(prompt)
    st.session_state.chat_history.append({"content": prompt, "label": label, "confidence": conf})
    st.rerun()
