from keras.models import load_model

# Load the trained CNN model
model = load_model('traffic_model.h5')
print("Model loaded successfully!")

