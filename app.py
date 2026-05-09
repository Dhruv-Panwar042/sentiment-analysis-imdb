import streamlit as st
import joblib
import re

# ── Page config ──────────────────────────────────────────────
st.set_page_config(
    page_title="IMDB Sentiment Analyzer",
    page_icon="🎬",
    layout="centered"
)

# ── Load saved model & vectorizer ────────────────────────────
@st.cache_resource
def load_model():
    model = joblib.load('sentiment_model.pkl')
    tfidf = joblib.load('tfidf_vectorizer.pkl')
    return model, tfidf

model, tfidf = load_model()

# ── Text cleaning (same as notebook) ─────────────────────────
def clean_text(text):
    text = re.sub(r'<.*?>', ' ', text)
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# ── UI ───────────────────────────────────────────────────────
st.title("🎬 IMDB Sentiment Analyzer")
st.write("Enter a movie review below and the model will predict whether it's **Positive** or **Negative**.")

st.divider()

review = st.text_area(
    "✍️ Your Movie Review",
    placeholder="e.g. The movie was absolutely brilliant! Great acting and storyline...",
    height=150
)

analyze_btn = st.button("Analyze Sentiment", type="primary", use_container_width=True)

# ── Prediction ───────────────────────────────────────────────
if analyze_btn:
    if review.strip() == "":
        st.warning("⚠️ Please enter a review before clicking Analyze.")
    else:
        cleaned    = clean_text(review)
        vec        = tfidf.transform([cleaned])
        pred       = model.predict(vec)[0]
        prob       = model.predict_proba(vec)[0]
        confidence = max(prob) * 100

        st.divider()

        if pred == 1:
            st.success("😊 **POSITIVE** Review")
        else:
            st.error("😞 **NEGATIVE** Review")

        st.metric(label="Confidence Score", value=f"{confidence:.1f}%")
        st.progress(int(confidence))

        word_count = len(review.split())
        st.caption(f"📝 Review length: {word_count} words")

# ── Sidebar ──────────────────────────────────────────────────
with st.sidebar:
    st.header("ℹ️ About")
    st.write(
        "This app uses a **Logistic Regression** model trained on "
        "50,000 IMDB movie reviews with **TF-IDF** feature extraction."
    )
    st.divider()
    st.header("📊 Model Info")
    st.write("- **Model:** Logistic Regression")
    st.write("- **Features:** TF-IDF (50k, bigrams)")
    st.write("- **Dataset:** IMDB (25k train / 25k test)")
    st.write("- **Accuracy:** ~88%")
    st.divider()
    st.header("💡 Try These")
    st.code("One of the best films I've ever seen. Absolutely loved it!", language=None)
    st.code("Complete waste of time. Terrible plot and bad acting.", language=None)