# traffic_cnn_model.py
import os
import numpy as np
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import train_test_split

# =========================
# Step 1: Load and preprocess dataset
# =========================
def load_data(data_dir, img_size=(128, 128)):
    X = []
    y = []

    # Only include folders (e.g., dense, sparse)
    labels = [folder for folder in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, folder))]
    label_dict = {label: idx for idx, label in enumerate(labels)}

    for label in labels:
        folder_path = os.path.join(data_dir, label)
        for file in os.listdir(folder_path):
            file_path = os.path.join(folder_path, file)
            try:
                img = load_img(file_path, target_size=img_size)      # resize
                img_array = img_to_array(img) / 255.0                # normalize
                X.append(img_array)
                y.append(label_dict[label])
            except Exception as e:
                print(f"Skipping file {file_path}: {e}")

    X = np.array(X)
    y = np.array(y)
    y = to_categorical(y, num_classes=len(labels))            # one-hot encoding
    return X, y, labels

# Replace with your dataset paths
train_dir = r"C:\Users\athar\OneDrive\Desktop\TrafficProject\Dataset\archive\trafficnet_dataset_v1\train"
test_dir = r"C:\Users\athar\OneDrive\Desktop\TrafficProject\Dataset\archive\trafficnet_dataset_v1\test"

X_train, y_train, labels = load_data(train_dir)
X_test, y_test, _ = load_data(test_dir)

print(f"Training samples: {X_train.shape[0]}, Test samples: {X_test.shape[0]}")
print("Labels:", labels)

# =========================
# Step 2: Build CNN Model
# =========================
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(128,128,3)),
    MaxPooling2D((2,2)),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D((2,2)),

    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D((2,2)),

    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(len(labels), activation='softmax')  # output layer
])

model.compile(optimizer=Adam(learning_rate=0.001),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

model.summary()

# =========================
# Step 3: Train the model
# =========================
history = model.fit(X_train, y_train,
                    epochs=20,
                    batch_size=32,
                    validation_data=(X_test, y_test))

# =========================
# Step 4: Save the model
# =========================
model.save("traffic_model.h5")
print("Model saved as traffic_model.h5")
