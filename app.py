
import streamlit as st
import joblib
import json
from pathlib import Path

# Project paths
BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "model" / "fake_news_model.pkl"
METRICS_PATH = BASE / "model" / "metrics.json"

# Page configuration
st.set_page_config(
    page_title="Fake News Detection",
    page_icon="📰",
    layout="centered"
)

# Load model
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

# Load metrics
with open(METRICS_PATH, "r") as f:
    metrics = json.load(f)

# Header
st.title("📰 Fake News Detection System")
st.subheader("Machine Learning & NLP Based Project")

st.write(
    "Enter a news article below to check the model's prediction."
)

# Model accuracy
accuracy = metrics["accuracy"] * 100

st.metric(
    "Model Test Accuracy",
    f"{accuracy:.2f}%"
)

st.divider()

# News input
st.subheader("🔍 Check Your News")

news = st.text_area(
    "Enter News Here:",
    height=200,
    placeholder="Paste your news article here..."
)

# Prediction button
if st.button("Check News", type="primary"):

    if len(news.strip()) < 20:
        st.warning("Please enter a longer news article.")

    else:
        prediction = model.predict([news])[0]

        probabilities = model.predict_proba([news])[0]
        confidence = max(probabilities) * 100

        if prediction == "FAKE":
            st.error("❌ Model Prediction: FAKE NEWS")

        else:
            st.success("✅ Model Prediction: REAL NEWS")

        st.write(
            f"**Model Confidence:** {confidence:.2f}%"
        )

        st.progress(float(confidence / 100))

        st.info(
            "This is a machine learning prediction, "
            "not independent verification of the news."
        )

st.divider()

# Footer
st.subheader("📊 Model Information")

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Total Dataset",
        f'{metrics["dataset_size"]:,}'
    )

with col2:
    st.metric(
        "Test Samples",
        f'{metrics["test_size"]:,}'
    )

st.caption(
    "Fake News Detection Project | Python | "
    "Machine Learning | NLP"
)

