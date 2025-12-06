import numpy as np
from keras.models import load_model
from keras.utils import img_to_array, load_img

# Load the trained model
model = load_model('traffic_model.h5')
print("Model loaded successfully!")

# Path to your test image
img_path = r"C:\Users\athar\OneDrive\Desktop\TrafficProject\Dataset\archive\trafficnet_dataset_v1\train\dense_traffic\images_297.jpg"
  # replace with actual image

# Load image and resize to match training size
img = load_img(img_path, target_size=(128, 128))  # same as model input
img_array = img_to_array(img) / 255.0  # normalize pixel values
img_array = np.expand_dims(img_array, axis=0)  # add batch dimension

# Predict traffic density
prediction = model.predict(img_array)
predicted_class = np.argmax(prediction, axis=1)  # get index of max probability
print("Predicted class index:", predicted_class)

labels = ['dense', 'sparse', 'moderate']  # change according to your training
print("Predicted traffic density:", labels[predicted_class[0]])
