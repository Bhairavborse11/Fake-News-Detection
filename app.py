
import streamlit as st
import joblib
import json
from pathlib import Path

# ---------------- PROJECT PATHS ----------------
BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "model" / "fake_news_model.pkl"
METRICS_PATH = BASE / "model" / "metrics.json"

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="TruthLens AI",
    page_icon="📰",
    layout="wide"
)

# ---------------- CUSTOM DESIGN ----------------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #020617, #0f172a, #172554);
    color: #f8fafc;
}

.block-container {
    max-width: 1100px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

h1, h2, h3 {
    color: #e2e8f0 !important;
}

p, label {
    color: #cbd5e1 !important;
}

div[data-testid="stMetric"] {
    background: rgba(30, 41, 59, 0.85);
    border: 1px solid #334155;
    padding: 20px;
    border-radius: 14px;
}

.stTextInput input,
.stTextArea textarea {
    background-color: #1e293b !important;
    color: white !important;
    border: 1px solid #475569 !important;
    border-radius: 10px !important;
}

.stButton button,
.stFormSubmitButton button {
    background: linear-gradient(90deg, #0891b2, #2563eb);
    color: white !important;
    border: none;
    border-radius: 10px;
    font-weight: bold;
    padding: 12px;
}

div[data-testid="stForm"] {
    background: rgba(30, 41, 59, 0.65);
    padding: 22px;
    border: 1px solid #334155;
    border-radius: 16px;
}

footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# ---------------- INITIALIZE HISTORY ----------------
if "history" not in st.session_state:
    st.session_state.history = []


# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


try:
    model = load_model()

    with open(METRICS_PATH, "r") as f:
        metrics = json.load(f)

except Exception as e:
    st.error(f"Unable to load model or metrics: {e}")
    st.stop()


# ---------------- TRUTHLENS AI HOME PAGE ----------------
st.markdown("""
<div style="
    background: linear-gradient(135deg,#07152D,#12345A);
    padding:35px;
    border-radius:20px;
    border:1px solid #256080;
    text-align:center;
">
    <div style="font-size:42px;">🛡️</div>
    <h1 style="color:#FFFFFF;">TruthLens AI</h1>
    <p style="color:#67E8F9; font-size:14px;
    letter-spacing:3px;">INTELLIGENT NEWS VERIFICATION</p>
    <h2 style="color:#FFFFFF;">
        Don't Just Read News. Verify It.
    </h2>
    <p style="color:#CBD5E1; font-size:16px;">
        Analyze news articles using Machine Learning
        and Natural Language Processing.
    </p>
</div>
""", unsafe_allow_html=True)

st.write("")

c1, c2, c3 = st.columns(3)

with c1:
    st.info("🛡️ Smart News Detection")

with c2:
    st.info("⚡ Instant AI Prediction")

with c3:
    st.info("📊 Confidence Analysis")

st.divider()

st.header("Welcome to TruthLens AI")
st.write(
    "Your intelligent platform for analyzing news authenticity. "
    "Enter a news article below to get an AI-based prediction."
)


# ---------------- DASHBOARD ----------------
st.divider()
st.header("📊 Model Dashboard")

accuracy = metrics["accuracy"] * 100

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Model Test Accuracy", f"{accuracy:.2f}%")

with col2:
    st.metric("Total Dataset", f'{metrics["dataset_size"]:,}')

with col3:
    st.metric("Test Samples", f'{metrics["test_size"]:,}')


# ---------------- NEWS VERIFICATION FORM ----------------
st.divider()
st.header("🔍 News Verification")

with st.form("news_form"):

    st.subheader("📝 News Details")

    headline = st.text_input(
        "News Headline",
        placeholder="Enter news headline..."
    )

    col1, col2 = st.columns(2)

    with col1:
        source = st.text_input(
            "News Source",
            placeholder="Example: BBC, Times of India"
        )

    with col2:
        news_date = st.date_input("Publication Date")

    news = st.text_area(
        "News Content",
        height=220,
        placeholder="Paste complete news article here..."
    )

    submitted = st.form_submit_button(
        "🔎 ANALYZE NEWS",
        use_container_width=True
    )


# ---------------- PREDICTION ----------------
if submitted:

    if len(news.strip()) < 20 and len(headline.strip()) < 20:
        st.warning(
            "Please enter a headline or news content "
            "with at least 20 characters."
        )

    else:
        text_to_check = headline.strip() + " " + news.strip()

        try:
            prediction = model.predict([text_to_check])[0]

            probabilities = model.predict_proba([text_to_check])[0]
            confidence = max(probabilities) * 100

            # Save prediction history
            st.session_state.history.append({
                "Headline": headline or "Not provided",
                "Prediction": str(prediction),
                "Confidence": f"{confidence:.2f}%",
                "Source": source or "Not provided"
            })

            # Show result
            st.divider()
            st.header("📊 News Analysis Result")

            if str(prediction).upper() == "FAKE":
                st.error("❌ MODEL PREDICTION: FAKE NEWS")
            else:
                st.success("✅ MODEL PREDICTION: REAL NEWS")

            st.metric("Model Confidence", f"{confidence:.2f}%")

            st.progress(float(confidence / 100))

            with st.expander("View News Details"):
                st.write("**Headline:**", headline or "Not provided")
                st.write("**Source:**", source or "Not provided")
                st.write("**Publication Date:**", news_date)
                st.write("**News Content:**", news or "Not provided")

            st.info(
                "This is a machine learning prediction, "
                "not independent verification of the news. "
                "Always check reliable news sources."
            )

        except Exception as e:
            st.error(f"Prediction error: {e}")


# ---------------- PREDICTION HISTORY ----------------
st.divider()
st.header("📚 Prediction History")

if st.session_state.history:

    for i, item in enumerate(reversed(st.session_state.history), 1):

        with st.expander(f"News Analysis {i}"):

            st.write("**Headline:**", item["Headline"])
            st.write("**Prediction:**", item["Prediction"])
            st.write("**Confidence:**", item["Confidence"])
            st.write("**Source:**", item["Source"])

    if st.button("🗑️ Clear History"):
        st.session_state.history = []
        st.rerun()

else:
    st.info("No news analyzed yet.")


# ---------------- ABOUT PROJECT ----------------
st.divider()
st.header("ℹ️ About This Project")

st.write("""
TruthLens AI is a Machine Learning and NLP based
Fake News Detection application.

Technologies Used:
- Python
- Machine Learning
- Natural Language Processing (NLP)
- TF-IDF Vectorization
- Logistic Regression
- Streamlit
""")


# ---------------- FOOTER ----------------
st.divider()

st.markdown("""
<div style="text-align:center; padding:20px; color:#94a3b8;">
    <h3>🛡️ TruthLens AI</h3>
    <p>Python | Machine Learning | NLP | Streamlit</p>
    <p>Fake News Detection Project</p>
</div>
""", unsafe_allow_html=True)
