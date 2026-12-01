import streamlit as st
import numpy as np
import pandas as pd
import tensorflow as tf

st.set_page_config(page_title="Human Activity Recognition")
st.title("🚶 Human Activity Recognition System")
st.write("CNN + LSTM Model - Accuracy 95%")

labels = ["WALKING","WALKING_UPSTAIRS","WALKING_DOWNSTAIRS","SITTING","STANDING","LAYING"]

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("har_model.keras")

model = load_model()
st.success("✅ har_model.keras loaded")

uploaded = st.file_uploader("Upload HAR Test Data (.txt)", type=["txt"])

if uploaded is not None:
    data = pd.read_csv(uploaded, sep=r'\s+', header=None).values
    st.write(f"Data shape: {data.shape} - File sahi hai")
    
    # YE LINE FIX KI HAI - pehle galat reshape tha
    # Model ko (samples, 1, 561) chahiye, (samples, 561, 1) nahi
    X = data.reshape(data.shape[0], 1, data.shape[1])
    st.write(f"Model input shape: {X.shape}")

    if st.button("Predict"):
        predictions = model.predict(X, verbose=0)
        pred_labels = [labels[np.argmax(p)] for p in predictions]
        
        st.subheader("Predictions:")
        for i, lab in enumerate(pred_labels[:20]):
            conf = np.max(predictions[i])*100
            st.write(f"{i+1}. **{lab}** - {conf:.1f}%")
        
        st.bar_chart(pd.DataFrame(predictions[:5], columns=labels))

