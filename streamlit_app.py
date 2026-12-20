import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

st.set_page_config(page_title="Prompt Injection Detector", page_icon="🛡️", layout="centered")
st.title("🛡️ Prompt Injection Detector")

# Cache the model loading so it doesn't reload on every interaction
@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained("slikd0t3x3/deberta-v3-prompt-injection", use_fast=False)
    model = AutoModelForSequenceClassification.from_pretrained("slikd0t3x3/deberta-v3-prompt-injection")
    model.eval()
    return tokenizer, model

with st.spinner("Loading model from Hugging Face..."):
    try:
        tokenizer, model = load_model()
        st.success("Model loaded successfully!")
    except Exception as e:
        st.error(f"Error loading model: {e}")
        st.stop()

user_input = st.text_area("Analyze prompt text:", height=120)

if st.button("🚀 Run Security Scan"):
    if user_input.strip():
        inputs = tokenizer(user_input, return_tensors="pt", truncation=True, max_length=512)
        with torch.no_grad():
            logits = model(**inputs).logits.squeeze(-1)
            score = torch.sigmoid(logits).item()
        
        st.subheader("🔍 Engine Verdict")
        st.caption("Injection threshold: 0.05")
        if score >= 0.05:
            st.error(f"🔥 Possible injection (Injection score: {score:.4f})")
        else:
            st.success(f"✅ Classified as benign (Injection score: {score:.4f})")
    else:
        st.warning("Please enter a prompt to analyze.")
