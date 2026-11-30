import streamlit as st
import numpy as np
import tensorflow as tf
import pandas as pd
from PIL import Image

# Page configuration
st.set_page_config(
    page_title="MNIST Digit Recognition",
    layout="wide"
)

# Load trained model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("mnist_cnn_model.keras")

model = load_model()

# Application heading
st.title("Handwritten Digit Recognition")

st.write(
    "A Convolutional Neural Network (CNN) that recognizes "
    "handwritten digits from 0 to 9."
)

st.divider()

# Project information
st.info(
    "Upload a handwritten digit image. "
    "Our trained CNN model will predict the digit."
)

# Image uploader
uploaded_file = st.file_uploader(
    "Upload your handwritten digit",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("L")

    # Display uploaded image
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Uploaded Image")
        st.image(image, width=250)

    # Image preprocessing
    image = image.resize((28, 28))
    image_array = np.array(image)

    # Invert image if background is white
    if np.mean(image_array) > 127:
        image_array = 255 - image_array

    # Normalize pixel values
    image_array = image_array / 255.0

    # Reshape for CNN
    image_array = image_array.reshape(1, 28, 28, 1)

    # Predict digit
    predictions = model.predict(image_array, verbose=0)

    predicted_digit = np.argmax(predictions)
    confidence = np.max(predictions) * 100

    with col2:
        st.subheader("Prediction Result")

        st.metric(
            label="Predicted Digit",
            value=str(predicted_digit)
        )

        st.metric(
            label="Confidence",
            value=f"{confidence:.2f}%"
        )

        st.progress(float(np.max(predictions)))

    st.divider()

    # Display probability chart
    st.subheader("Prediction Probabilities")

    probability_data = pd.DataFrame({
        "Digit": [str(i) for i in range(10)],
        "Probability": predictions[0] * 100
    })

    st.bar_chart(
        probability_data.set_index("Digit")
    )

    # Model information
    with st.expander("About the CNN Model"):
        st.write("Dataset: MNIST")
        st.write("Architecture: Convolutional Neural Network")
        st.write("Training images: 60,000")
        st.write("Testing images: 10,000")
        st.write("Test accuracy: 98.50%")
        st.write("Framework: TensorFlow and Keras")

else:
    st.warning("Please upload an image to get a prediction.")

# Footer
st.divider()
st.caption("MNIST Handwritten Digit Recognition | Built using Python, TensorFlow and Streamlit")
