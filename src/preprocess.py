import pandas as pd
import numpy as np
import os
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split

class FER2013Preprocessor:
    def __init__(self, csv_path):
        self.csv_path = csv_path
        self.img_size = 48
        self.num_classes = 7
        self.emotion_labels = {
            0: 'Angry', 
            1: 'Disgust', 
            2: 'Fear', 
            3: 'Happy', 
            4: 'Sad', 
            5: 'Surprise', 
            6: 'Neutral'
        }

    def load_data(self):
        """Loads FER-2013 dataset from CSV."""
        if not os.path.exists(self.csv_path):
            raise FileNotFoundError(
                f"Dataset not found at {self.csv_path}. "
                "Please download fer2013.csv and place it in the data/ directory."
            )
        
        df = pd.read_csv(self.csv_path)
        
        # Pixels are space-separated strings
        pixels = df['pixels'].tolist()
        width, height = self.img_size, self.img_size
        
        X = []
        for pixel_sequence in pixels:
            face = [int(pixel) for pixel in pixel_sequence.split(' ')]
            face = np.asarray(face).reshape(width, height)
            X.append(face.astype('float32') / 255.0) # Normalize to [0, 1]
            
        X = np.expand_dims(np.array(X), -1) # Add channel dimension (grayscale)
        y = to_categorical(df['emotion'], num_classes=self.num_classes)
        
        return X, y

    def get_splits(self, X, y, test_size=0.1, val_size=0.1):
        """Splits data into train, validation, and test sets."""
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
        X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=val_size/(1-test_size), random_state=42)
        
        return (X_train, y_train), (X_val, y_val), (X_test, y_test)

if __name__ == "__main__":
    # Example usage/test
    DATA_PATH = os.path.join("data", "fer2013.csv")
    try:
        preprocessor = FER2013Preprocessor(DATA_PATH)
        print("Loading data...")
        X, y = preprocessor.load_data()
        print(f"Loaded {X.shape[0]} images.")
        (X_train, y_train), (X_val, y_val), (X_test, y_test) = preprocessor.get_splits(X, y)
        print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
    except Exception as e:
        print(f"Error: {e}")
