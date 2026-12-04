"""Streamlit demo: paste a product review and get its sentiment.
Run:  streamlit run app.py   (train first with: python src/train.py)
"""
from pathlib import Path

import joblib
import streamlit as st

from src.train import normalise  # noqa: F401  (needed to unpickle the vectoriser)

model = joblib.load(Path(__file__).parent / "models" / "sentiment_model.joblib")

st.set_page_config(page_title="Review Sentiment", page_icon="💬")
st.title("💬 Product Review Sentiment")
text = st.text_area("Paste a customer review",
                    "Loved the colour but the fabric is thin and it runs small.")
if text.strip():
    p = float(model.predict_proba([text])[0, 1])
    st.metric("Positive probability", f"{p:.0%}")
    if p >= 0.5:
        st.success("Positive review")
    else:
        st.error("Negative review: route to the quality team")
