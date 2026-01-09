import os
import matplotlib.pyplot as plt
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from src.preprocess import FER2013Preprocessor
from src.model import build_cnn_model

def train_model(data_path, model_save_path):
    """
    Trains the CNN model on the FER-2013 dataset.
    """
    # 1. Load and preprocess data
    preprocessor = FER2013Preprocessor(data_path)
    X, y = preprocessor.load_data()
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = preprocessor.get_splits(X, y)

    # 2. Build model
    model = build_cnn_model(input_shape=(48, 48, 1), num_classes=7)

    # 3. Callbacks
    checkpoint = ModelCheckpoint(
        model_save_path, 
        monitor='val_accuracy', 
        save_best_only=True, 
        mode='max', 
        verbose=1
    )
    early_stopping = EarlyStopping(
        monitor='val_loss', 
        patience=10, 
        verbose=1, 
        restore_best_weights=True
    )
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss', 
        factor=0.2, 
        patience=3, 
        verbose=1, 
        min_lr=0.00001
    )

    callbacks = [checkpoint, early_stopping, reduce_lr]

    # 4. Train
    print("Starting training...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=50,
        batch_size=64,
        callbacks=callbacks
    )

    # 5. Evaluate on test set
    loss, accuracy = model.evaluate(X_test, y_test)
    print(f"Test Accuracy: {accuracy*100:.2f}%")

    # 6. Plot results
    plot_training_history(history)
    
    return model

def plot_training_history(history):
    """Plots accuracy and loss curves."""
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    epochs = range(1, len(acc) + 1)

    plt.figure(figsize=(12, 5))
    
    # Accuracy
    plt.subplot(1, 2, 1)
    plt.plot(epochs, acc, 'b', label='Training accuracy')
    plt.plot(epochs, val_acc, 'r', label='Validation accuracy')
    plt.title('Training and Validation Accuracy')
    plt.legend()

    # Loss
    plt.subplot(1, 2, 2)
    plt.plot(epochs, loss, 'b', label='Training loss')
    plt.plot(epochs, val_loss, 'r', label='Validation loss')
    plt.title('Training and Validation Loss')
    plt.legend()

    plt.tight_layout()
    plt.savefig(os.path.join('models', 'training_history.png'))
    plt.show()

if __name__ == "__main__":
    DATA_PATH = os.path.join("data", "fer2013.csv")
    MODEL_SAVE_PATH = os.path.join("models", "emotion_model.h5")
    
    if not os.path.exists('models'):
        os.makedirs('models')

    try:
        train_model(DATA_PATH, MODEL_SAVE_PATH)
    except Exception as e:
        print(f"Error during training: {e}")
