import streamlit as st
import cv2
import numpy as np
from PIL import Image
import os
from tensorflow.keras.models import load_model

# Constants
MODEL_PATH = os.path.join("models", "emotion_model.h5")
CASCADE_PATH = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
EMOTION_LABELS = {
    0: 'Angry', 1: 'Disgust', 2: 'Fear', 
    3: 'Happy', 4: 'Sad', 5: 'Surprise', 6: 'Neutral'
}

st.set_page_config(page_title="Emotion AI Dashboard", layout="wide")

@st.cache_resource
def load_emotion_model():
    if os.path.exists(MODEL_PATH):
        return load_model(MODEL_PATH)
    return None

def detect_emotions(image, model):
    face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
    img_array = np.array(image.convert('RGB'))
    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    results = []
    
    for (x, y, w, h) in faces:
        roi_gray = gray[y:y+h, x:x+w]
        roi_gray = cv2.resize(roi_gray, (48, 48), interpolation=cv2.INTER_AREA)
        roi = roi_gray.astype('float32') / 255.0
        roi = np.expand_dims(roi, axis=0)
        roi = np.expand_dims(roi, axis=-1)
        
        preds = model.predict(roi, verbose=0)[0]
        results.append({
            'box': (x, y, w, h),
            'label': EMOTION_LABELS[np.argmax(preds)],
            'confidence': np.max(preds),
            'all_preds': preds
        })
        
    return img_array, results

def main():
    st.title("🎭 Real-Time Face Emotion Recognition")
    st.markdown("### Powered by CNN & TensorFlow")

    model = load_emotion_model()
    
    if model is None:
        st.error(f"Model not found at {MODEL_PATH}. Please train the model first using `python src/train.py`.")
        return

    sidebar = st.sidebar
    mode = sidebar.selectbox("Choose Mode", ["Image Upload", "About the Project"])

    if mode == "Image Upload":
        uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
        
        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            processed_img, detections = detect_emotions(image, model)
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                # Draw bounding boxes
                for det in detections:
                    x, y, w, h = det['box']
                    cv2.rectangle(processed_img, (x, y), (x+w, y+h), (0, 255, 0), 4)
                    cv2.putText(processed_img, det['label'], (x, y-10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 4)
                
                st.image(processed_img, caption="Processed Image", use_container_width=True)
            
            with col2:
                st.subheader("Detections")
                for i, det in enumerate(detections):
                    st.write(f"**Face {i+1}: {det['label']}** ({det['confidence']:.2f})")
                    # Show probability bar chart
                    chart_data = {EMOTION_LABELS[j]: float(det['all_preds'][j]) for j in range(7)}
                    st.bar_chart(chart_data)

    elif mode == "About the Project":
        st.info("This system uses a Deep Convolutional Neural Network trained on the FER-2013 dataset.")
        st.write("The model classifies faces into 7 emotions: Angry, Disgust, Fear, Happy, Sad, Surprise, and Neutral.")
        st.write("Built with TensorFlow, OpenCV, and Streamlit.")

if __name__ == "__main__":
    main()
