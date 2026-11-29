import streamlit as st
import pickle
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences

st.set_page_config(
    page_title="SMS Spam Detection",
    page_icon="📩"
)

@st.cache_resource
def load_artifacts():
    model = tf.keras.models.load_model("spam_model.keras")

    with open("tokenizer.pkl", "rb") as file:
        tokenizer = pickle.load(file)

    return model, tokenizer

model, tokenizer = load_artifacts()

max_length = 20

st.title("📩 SMS Spam Detection Using LSTM")

st.write("Enter your SMS message to check whether it is Spam or Normal.")

message = st.text_area("Enter Your SMS Message")

if st.button("Check Message"):

    if message.strip():

        sequence = tokenizer.texts_to_sequences([message])

        padded = pad_sequences(
            sequence,
            maxlen=max_length,
            padding='post'
        )

        prediction = model.predict(padded, verbose=0)[0][0]

        if prediction >= 0.5:
            st.error("🚫 This is a SPAM Message")
        else:
            st.success("✅ This is a NORMAL Message")

        st.write(
            "Spam Probability:",
            round(float(prediction) * 100, 2),
            "%"
        )

    else:
        st.warning("Please enter a message first.")
