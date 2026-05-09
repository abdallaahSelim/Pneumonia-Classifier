import base64

import streamlit as st
from PIL import ImageOps, Image
import numpy as np


def set_background(image_file):
    with open(image_file, "rb") as f:
        img_data = f.read()
    b64_encoded = base64.b64encode(img_data).decode()
    style = f"""
        <style>
        .stApp {{
            background-image: url("data:image/png;base64,{b64_encoded}");
            background-size: cover;
            background-position: center 20%;
            background-attachment: fixed;
        }}

        /* تصميم الكارت اللي شايل الكلام */
        .stMarkdown div[data-testid="stMarkdownContainer"] h1 {{

    background: rgba(255, 255, 255, 0.12);

    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);

    padding: 25px;

    border-radius: 20px;

    border: 1px solid rgba(255, 255, 255, 0.2);

    text-shadow: 2px 2px 6px rgba(0,0,0,0.6);

    width: 100%;

    text-align: center;

    font-size: 60px;

    margin-top: -40px;

    margin-bottom: 80px;
}}


/* ================= HEADER ================= */

.stMarkdown div[data-testid="stMarkdownContainer"] h2 {{

    background: rgba(255, 255, 255, 0.10);

    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);

    padding: 18px;

    border-radius: 15px;

    border: 1px solid rgba(255, 255, 255, 0.2);

    text-shadow: 2px 2px 5px rgba(0,0,0,0.5);

    width: 100%;

    text-align: center;

    font-size: 36px;

    margin-bottom: 50px;
}}

        /* تظليل خفيف للخلفية كلها عشان الصورة متشتتش العين */
        .stApp::before {{
            content: "";
            position: absolute;
            top: 0; left: 0; width: 100%; height: 100%;
            background: rgba(0, 0, 0, 0.3);
            z-index: -1;
        }}
        </style>
    """
    st.markdown(style, unsafe_allow_html=True)


def classify(image, model, class_names):
    """
    This function takes an image, a model, and a list of class names and returns the predicted class and confidence
    score of the image.

    Parameters:
        image (PIL.Image.Image): An image to be classified.
        model (tensorflow.keras.Model): A trained machine learning model for image classification.
        class_names (list): A list of class names corresponding to the classes that the model can predict.

    Returns:
        A tuple of the predicted class name and the confidence score for that prediction.
    """
    # convert image to (224, 224)
    image = ImageOps.fit(image, (224, 224), Image.Resampling.LANCZOS)

    # convert image to numpy array
    image_array = np.asarray(image)

    # normalize image
    normalized_image_array = (image_array.astype(np.float32) / 127.5) - 1

    # set model input
    data = np.ndarray(shape=(1, 224, 224, 3), dtype=np.float32)
    data[0] = normalized_image_array

    # make prediction
    prediction = model.predict(data)
    index = np.argmax(prediction)
    index = 0 if prediction[0][0] > 0.95 else 1
    class_name = class_names[index]
    confidence_score = prediction[0][index]

    return class_name, confidence_score