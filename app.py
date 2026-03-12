import streamlit as st
import joblib
import re
import nltk
import pandas as pd
from nltk.corpus import stopwords

# --- UI CONFIGURATION ---
st.set_page_config(page_title="Sentify AI", page_icon="🛍️")

# Custom CSS for an innovative look
st.markdown("""
    <style>
    .stApp { background: #f8fafc; }
    .main-card {
        padding: 30px;
        border-radius: 20px;
        background: white;
        box-shadow: 0 10px 25px rgba(0,0,0,0.05);
    }
    .stButton>button {
        width: 100%;
        border-radius: 12px;
        height: 3em;
        background-color: #2874f0;
        color: white;
        font-weight: bold;
    }
    </style>
    """, unsafe_allow_html=True)

# --- BACKEND LOGIC (Loaded into the same memory space) ---
@st.cache_resource # Prevents reloading model on every click
def load_model_assets():
    try:
        model = joblib.load('sentiment_model.pkl')
        tfidf = joblib.load('tfidf_vectorizer.pkl')
        nltk.download('stopwords', quiet=True)
        return model, tfidf
    except FileNotFoundError:
        st.error("Missing files! Place 'sentiment_model.pkl' and 'tfidf_vectorizer.pkl' in the folder.")
        return None, None

def process_review(text):
    stop_words = set(stopwords.words('english'))
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = [word for word in text.split() if word not in stop_words]
    return " ".join(tokens)

# --- APP LAYOUT ---
st.title("🛍️ Flipkart Review Decoder")
st.write("Instant sentiment analysis without any external API or server calls.")

model, tfidf = load_model_assets()

if model and tfidf:
    # Innovative Input Feature
    user_input = st.text_area("Customer Feedback:", placeholder="Example: The product is great but delivery was late...", height=150)
    
    if st.button("Analyze Emotion"):
        if user_input.strip():
            # Run "Backend" code directly
            cleaned = process_review(user_input)
            vectorized = tfidf.transform([cleaned]).toarray()
            
            prediction = model.predict(vectorized)[0]
            probs = model.predict_proba(vectorized)[0]
            confidence = max(probs)

            # Display "Frontend" results instantly
            st.divider()
            
            # Dynamic Styling based on Result
            if prediction == "Positive":
                st.success(f"### Result: {prediction} 😊")
                st.balloons()
            elif prediction == "Negative":
                st.error(f"### Result: {prediction} 😡")
            else:
                st.warning(f"### Result: {prediction} 😐")

            # Progress Bar for Confidence
            # Visual Confidence Gauge
            st.write(f"**Confidence Level:** {confidence*100:.2f}%")
            st.progress(float(confidence))
            
            # Probability Breakdown
            with st.expander("View Detailed Probability Metrics"):
                chart_data = pd.DataFrame({
                    'Sentiment': ['Negative', 'Neutral', 'Positive'],
                    'Score': [probs[0], probs[1], probs[2]]
                })
                st.bar_chart(chart_data.set_index('Sentiment'))
        else:
            st.warning("Please enter at least a few words to analyze.")