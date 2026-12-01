%%writefile app.py

import streamlit as st
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model

st.set_page_config(page_title="Human Activity Recognition")

st.title("Human Activity Recognition System")
st.write("CNN + LSTM Deep Learning Model")

@st.cache_resource
def load_har_model():
    return load_model("har_model.keras")

model = load_har_model()

activities = [
    "Walking",
    "Walking Upstairs",
    "Walking Downstairs",
    "Sitting",
    "Standing",
    "Laying"
]

uploaded_file = st.file_uploader(
    "Upload HAR Test Data (.txt)",
    type=["txt"]
)

if uploaded_file is not None:
    data = pd.read_csv(
        uploaded_file,
        sep=r"\s+",
        header=None
    )

    if data.shape[1] != 561:
        st.error("Please upload data containing 561 features.")
    else:
        X = data.values.reshape(-1, 561, 1)

        predictions = model.predict(X, verbose=0)
        predicted_classes = np.argmax(predictions, axis=1)

        st.subheader("Prediction Results")

        for i, prediction in enumerate(predicted_classes):
            st.success(
                f"Sample {i+1}: {activities[prediction]}"
            )
