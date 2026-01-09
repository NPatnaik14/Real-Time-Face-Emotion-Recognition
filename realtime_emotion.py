import cv2
import numpy as np
import os
from tensorflow.keras.models import load_model

class EmotionDetector:
    def __init__(self, model_path, cascade_path):
        self.model = load_model(model_path)
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        self.emotion_labels = {
            0: 'Angry', 
            1: 'Disgust', 
            2: 'Fear', 
            3: 'Happy', 
            4: 'Sad', 
            5: 'Surprise', 
            6: 'Neutral'
        }

    def detect_and_predict(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

        for (x, y, w, h) in faces:
            # Scale the bounding box slightly for better face focus
            roi_gray = gray[y:y+h, x:x+w]
            roi_gray = cv2.resize(roi_gray, (48, 48), interpolation=cv2.INTER_AREA)
            
            # Preprocess
            roi = roi_gray.astype('float32') / 255.0
            roi = np.expand_dims(roi, axis=0) # Batch dimension
            roi = np.expand_dims(roi, axis=-1) # Channel dimension

            # Predict
            preds = self.model.predict(roi, verbose=0)[0]
            label = self.emotion_labels[np.argmax(preds)]
            confidence = np.max(preds)

            # Draw
            color = (0, 255, 0) # Green for box
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, f"{label} ({confidence:.2f})", (x, y-10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        return frame

def main():
    MODEL_PATH = os.path.join("models", "emotion_model.h5")
    CASCADE_PATH = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'

    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model not found at {MODEL_PATH}. Run src/train.py first.")
        return

    detector = EmotionDetector(MODEL_PATH, CASCADE_PATH)
    cap = cv2.VideoCapture(0)

    print("Starting webcam... Press 'q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = detector.detect_and_predict(frame)
        cv2.imshow('Real-Time Emotion Recognition', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
