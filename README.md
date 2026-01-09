# Real-Time Face Emotion Recognition

A production-grade Facial Emotion Recognition system using CNNs and OpenCV, trained on the FER-2013 dataset.

## Project Structure
- `data/`: Placeholder for `fer2013.csv`.
- `src/`:
  - `preprocess.py`: Data loading and normalization logic.
  - `model.py`: CNN architecture definition.
  - `train.py`: Model training and evaluation script.
- `models/`: Stores the trained model and history plots.
- `realtime_emotion.py`: Main script for real-time webcam inference.

## Setup Instructions

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Download Dataset**:
   - Download the FER-2013 dataset (specifically `fer2013.csv`) from [Kaggle](https://www.kaggle.com/c/challenges-in-representation-learning-facial-expression-recognition-challenge/data).
   - Place `fer2013.csv` inside the `data/` folder.

3. **Train the Model**:
   ```bash
   python src/train.py
   ```
   *Note: Training may take some time depending on your hardware (GPU recommended).*

4. **Run via Streamlit Dashboard (Recommended)**:
   ```bash
   streamlit run streamlit_app.py
   ```

5. **Run Real-Time Detection (CLI)**:
   ```bash
   python realtime_emotion.py
   ```

## Features
- **CNN Architecture**: Multi-layer CNN with BatchNormalization and Dropout for robustness.
- **Real-Time Inference**: Optimized for low-latency facial detection and prediction using OpenCV.
- **Multi-Face Support**: Capable of detecting and classifying emotions for multiple people in a single frame.
- **Performance Tracking**: Automatically saves accuracy and loss curves after training.

## Dataset Details
The FER-2013 dataset contains 35,887 grayscale images (48x48) classified into 7 emotions:
0. Angry
1. Disgust
2. Fear
3. Happy
4. Sad
5. Surprise
6. Neutral
