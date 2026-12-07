import json
import sys
from pathlib import Path

import numpy as np
import streamlit as st
import nltk
from tensorflow.keras.models import load_model

# Project root and src imports
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from preprocessing import preprocess, download_nltk_resources
from sequence_utils import SimpleTokenizer, pad_sequences

MODEL_PATH = ROOT / "models" / "simple_rnn_model.keras"
TOKENIZER_PATH = ROOT / "models" / "tokenizer.json"
LABELS_PATH = ROOT / "models" / "label_names.json"
MAX_LEN = 40

st.set_page_config(page_title="AG News Classifier", page_icon="📰", layout="centered")
st.title("📰 AG News Article Classifier")
st.write("Enter an article title and description to predict its category.")

@st.cache_resource
def load_resources():
    missing = [p.name for p in (MODEL_PATH, TOKENIZER_PATH, LABELS_PATH) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing model assets: " + ", ".join(missing) +
            ". Run the export cell in the training notebook first."
        )

    # Download required NLTK data if it is not already installed.
    download_nltk_resources()

    model = load_model(MODEL_PATH)
    tokenizer = SimpleTokenizer.load(TOKENIZER_PATH)
    with open(LABELS_PATH, encoding="utf-8") as f:
        labels = json.load(f)
    return model, tokenizer, labels

try:
    model, tokenizer, labels = load_resources()
except Exception as exc:
    st.error(f"Could not load the classifier: {exc}")
    st.stop()

title = st.text_input("Article title")
description = st.text_area("Article description", height=180)

if st.button("Classify article", type="primary", use_container_width=True):
    raw_text = f"{title} {description}".strip()

    if not raw_text:
        st.warning("Please enter a title or a description.")
    else:
        # Must match the preprocessing used to create train['clean_text'].
        clean_text = preprocess(raw_text, use_stopwords=True, mode="lemma")
        sequence = tokenizer.texts_to_sequences([clean_text])
        padded = pad_sequences(
            sequence,
            maxlen=MAX_LEN,
            padding="post",
            truncating="post"
        )

        probabilities = model.predict(padded, verbose=0)[0]
        predicted_index = int(np.argmax(probabilities))
        predicted_label = labels[predicted_index]

        st.subheader("Prediction")
        st.success(f"Predicted category: **{predicted_label}**")

        st.subheader("Class probabilities")
        for label, probability in zip(labels, probabilities):
            st.write(f"**{label}** — {probability * 100:.2f}%")
            st.progress(float(probability))
