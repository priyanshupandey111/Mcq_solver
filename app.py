import os
import streamlit as st
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

st.set_page_config(page_title="Smart MCQ Solver - Model 1", page_icon="🧠")

st.title("🧠 Smart MCQ Solver")
st.caption("Model 1 — Word + Character TF-IDF + Logistic Regression")

# Optional Hugging Face token: kept in Streamlit Secrets if you want to
# demonstrate/use a HF-authenticated resource. Model 1 itself does not
# require Hugging Face because it is a classical TF-IDF + Logistic Regression model.
HF_TOKEN = os.getenv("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")

@st.cache_resource
def train_models():
    # Small built-in training examples so the Streamlit app is immediately
    # runnable. Replace these with your final training data/model artifacts
    # if your course expects the exact trained Kaggle model.
    texts = [
        "photosynthesis plants make food sunlight chlorophyll",
        "photosynthesis process plants convert light energy",
        "newton second law force mass acceleration",
        "force mass acceleration newton law",
        "capital of france paris",
        "france capital paris",
        "water chemical formula h2o",
        "h2o is chemical formula of water",
        "python programming language",
        "python is a programming language",
        "earth revolves around sun",
        "earth orbit sun",
        "mitosis cell division",
        "mitosis produces daughter cells",
        "gravity attracts objects toward earth",
        "gravity force attracts masses",
        "photosynthesis is unrelated to gravity",
        "paris is not the capital of france",
        "water formula is co2",
        "python is a database"
    ]
    labels = np.array([
        1,1,1,1,1,1,1,1,1,1,
        1,1,1,1,1,1,
        0,0,0,0
    ])

    word_vectorizer = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        max_features=5000
    )
    char_vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(3, 5),
        max_features=5000
    )

    X_word = word_vectorizer.fit_transform(texts)
    X_char = char_vectorizer.fit_transform(texts)
    X = np.hstack([X_word.toarray(), X_char.toarray()])

    word_model = LogisticRegression(C=10, max_iter=3000)
    char_model = LogisticRegression(C=10, max_iter=3000)

    word_model.fit(X_word, labels)
    char_model.fit(X_char, labels)

    return word_vectorizer, char_vectorizer, word_model, char_model

word_vec, char_vec, word_model, char_model = train_models()

st.subheader("Enter Question")
question = st.text_area(
    "Question",
    placeholder="Example: What is the process by which plants make food?"
)

st.subheader("Enter 5 Options")
options = {}
for letter in ["A", "B", "C", "D", "E"]:
    options[letter] = st.text_input(f"Option {letter}", key=f"opt_{letter}")

if st.button("Predict Top 3", type="primary"):
    if not question.strip() or any(not options[x].strip() for x in options):
        st.error("Please enter the question and all five options.")
    else:
        pairs = [
            f"{question.strip()} {options[x].strip()}"
            for x in ["A", "B", "C", "D", "E"]
        ]

        Xw = word_vec.transform(pairs)
        Xc = char_vec.transform(pairs)

        word_scores = word_model.predict_proba(Xw)[:, 1]
        char_scores = char_model.predict_proba(Xc)[:, 1]

        # Same idea as the notebook's word + character score blending.
        scores = (word_scores + char_scores) / 2.0

        ranked = sorted(
            zip(scores, ["A", "B", "C", "D", "E"]),
            reverse=True
        )

        st.success("Prediction completed!")
        st.subheader("Top 3 Predictions")

        for rank, (score, letter) in enumerate(ranked[:3], start=1):
            st.write(f"**{rank}. Option {letter}** — {options[letter]}")
            st.progress(
                min(max(float(score), 0.0), 1.0),
                text=f"Score: {score:.4f}"
            )

        with st.expander("Show all option scores"):
            for score, letter in ranked:
                st.write(f"Option {letter}: {score:.4f}")

st.divider()
st.caption(
    "Model 1: Word TF-IDF + Character TF-IDF + Logistic Regression. "
    "HF_TOKEN is read from Streamlit Secrets/environment when available."
)
