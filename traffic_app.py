import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import numpy as np

# Load trained model
model = load_model("traffic_model.h5")

# Class names
classes = ['dense', 'moderate', 'sparse']  # add 'accident' if you extended the model

# Streamlit title
st.title("Smart Traffic Image Classifier 🚦")

# Upload image
uploaded_file = st.file_uploader("Upload a traffic image", type=["jpg","png","jpeg"])

if uploaded_file is not None:
    # Display uploaded image
    st.image(uploaded_file, caption="Uploaded Image", use_column_width=True)
    
    # Preprocess image
    img = load_img(uploaded_file, target_size=(128,128))
    img_array = img_to_array(img)/255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    # Predict
    prediction = model.predict(img_array)
    predicted_class = classes[np.argmax(prediction)]
    
    # Show result
    st.success(f"Predicted Traffic Density: {predicted_class}")
