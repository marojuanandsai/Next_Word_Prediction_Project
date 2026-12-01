
import streamlit as st
import numpy as np
import re
from pathlib import Path

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.text import tokenizer_from_json
from tensorflow.keras.preprocessing.sequence import pad_sequences

st.set_page_config(
    page_title="Next Word Prediction",
    page_icon="💬",
    layout="centered"
)

MAX_LEN = 20
BASE_DIR = Path(__file__).resolve().parent


@st.cache_resource
def load_assets():
    model = load_model(BASE_DIR / "next_word_lstm.keras")

    with open(BASE_DIR / "tokenizer.json", "r", encoding="utf-8") as f:
        tokenizer = tokenizer_from_json(f.read())

    return model, tokenizer


model, tokenizer = load_assets()


def clean_input(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def predict_next_word(sentence):

    sentence = clean_input(sentence)

    if not sentence:
        return []

    sequence = tokenizer.texts_to_sequences([sentence])[0]

    if not sequence:
        return []

    padded = pad_sequences(
        [sequence],
        maxlen=MAX_LEN,
        padding="pre",
        truncating="pre"
    )

    probabilities = model.predict(padded, verbose=0)[0].copy()

    probabilities[0] = 0

    oov_id = tokenizer.word_index.get(tokenizer.oov_token)

    if oov_id is not None and oov_id < len(probabilities):
        probabilities[oov_id] = 0

    top_ids = np.argsort(probabilities)[-3:][::-1]

    results = []

    for idx in top_ids:
        word = tokenizer.index_word.get(int(idx), "<OOV>")

        if word.lower() not in ["<oov>", "<unk>"]:
            results.append({
                "Predicted Word": word,
                "Model Score (%)": round(
                    float(probabilities[idx]) * 100, 2
                )
            })

    return results


st.title("💬 Next Word Prediction")

st.write("Predict the next word using our LSTM Deep Learning model.")

st.info("Model: LSTM | Dataset: WikiText-2")

sentence = st.text_input(
    "Enter your sentence",
    placeholder="The game was"
)

if st.button("Predict Next Word", type="primary"):

    if not sentence.strip():
        st.warning("Please enter a sentence.")

    else:
        results = predict_next_word(sentence)

        if results:
            st.subheader("Prediction Results")

            st.success(
                f"Next predicted word: {results[0]['Predicted Word']}"
            )

            st.dataframe(
                results,
                use_container_width=True,
                hide_index=True
            )

        else:
            st.warning("No usable words found. Try another sentence.")

st.divider()

st.caption("Built using Python, TensorFlow, Keras and Streamlit.")
st.caption("Test Accuracy: 13.32%")
