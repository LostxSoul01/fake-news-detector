import streamlit as st
import joblib

# Load saved model and vectorizer
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

st.set_page_config(page_title="Fake News Detector", page_icon="📰")

st.title("📰 Fake News Detector")
st.write("Paste a news article's title and/or text below to check if it's likely fake or real.")

user_input = st.text_area("Article text", height=200, placeholder="Paste article title/content here...")

if st.button("Check"):
    if user_input.strip() == "":
        st.warning("Please enter some text first.")
    else:
        # Transform input using the same vectorizer
        input_tfidf = vectorizer.transform([user_input])
        prediction = model.predict(input_tfidf)[0]
        probability = model.predict_proba(input_tfidf)[0]

        if prediction == 1:
            st.success(f"✅ This looks like REAL news (confidence: {probability[1]*100:.1f}%)")
        else:
            st.error(f"🚨 This looks like FAKE news (confidence: {probability[0]*100:.1f}%)")

st.caption("Note: Model trained on the ISOT Fake and Real News dataset. Results reflect patterns in that specific dataset and may not generalize to all real-world news sources.")