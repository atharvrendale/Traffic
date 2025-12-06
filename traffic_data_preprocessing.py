import os
import numpy as np
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.utils import to_categorical


train_dir = r"C:\Users\athar\OneDrive\Desktop\TrafficProject\Dataset\archive\trafficnet_dataset_v1\train"
test_dir = r"C:\Users\athar\OneDrive\Desktop\TrafficProject\Dataset\archive\trafficnet_dataset_v1\test"
 

def load_data(data_dir, img_size=(128, 128)):
    """
    Load images and labels from a dataset folder.

    Args:
        data_dir (str): Path to dataset (train or test folder)
        img_size (tuple): Desired image size for resizing (width, height)

    Returns:
        X (np.array): Array of image data
        y (np.array): One-hot encoded labels
        labels (list): List of class names
    """
    X = []
    y = []
    
    # Get class folders
    labels = [folder for folder in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, folder))]
    label_dict = {label: idx for idx, label in enumerate(labels)}

    for label in labels:
        folder_path = os.path.join(data_dir, label)
        for file in os.listdir(folder_path):
            file_path = os.path.join(folder_path, file)
            
            # Skip non-image files
            if not (file.lower().endswith(".jpg") or file.lower().endswith(".png")):
                continue
            
            try:
                img = load_img(file_path, target_size=img_size)  # resize
                img_array = img_to_array(img) / 255.0  # normalize
                X.append(img_array)
                y.append(label_dict[label])
            except Exception as e:
                print(f"Skipping {file_path}: {e}")

    X = np.array(X)
    y = np.array(y)
    y = to_categorical(y, num_classes=len(labels))  # one-hot encode labels
    
    return X, y, labels


# loading train and test data 

X_train, y_train, labels = load_data(train_dir)
X_test, y_test, _ = load_data(test_dir)
print(f"Training samples: {X_train.shape[0]}, Test samples: {X_test.shape[0]}")
print("Labels:", labels)
