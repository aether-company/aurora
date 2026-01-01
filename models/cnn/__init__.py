import os
import numpy as np
import librosa
from tensorflow.keras.models import load_model
from sklearn.preprocessing import LabelEncoder
import joblib

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "emotion_cnn_model.h5")
ENCODER_PATH = os.path.join(BASE_DIR, "label_encoder.pkl")

# Global model and encoder (lazy initialization)
_model = None
_label_encoder = None

# ---------------------------
# FEATURE EXTRACTION
# ---------------------------
def extract_mel_spectrogram(file_path, sr=22050, n_mels=128, max_duration=3):
    try:
        y, sr = librosa.load(file_path, sr=sr, duration=max_duration)
        if len(y) < sr * max_duration:
            y = np.pad(y, (0, int(sr * max_duration) - len(y)), mode='constant')
        mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels)
        mel_db = librosa.power_to_db(mel_spec, ref=np.max)
        mel_db = (mel_db - mel_db.min()) / (mel_db.max() - mel_db.min())  # normalize
        return np.expand_dims(mel_db, axis=(0, -1))
    except Exception as e:
        print(f"[ERROR] Unable to process file {file_path}: {e}")
        return None

# ---------------------------
# MODEL LOADING
# ---------------------------
def get_model():
    global _model
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"❌ Model not found at {MODEL_PATH}")
        _model = load_model(MODEL_PATH)
        print(f"[INFO] CNN model loaded from {MODEL_PATH}")
    return _model

# ---------------------------
# LABEL ENCODER
# ---------------------------
def get_label_encoder():
    global _label_encoder
    if _label_encoder is None:
        if not os.path.exists(ENCODER_PATH):
            raise FileNotFoundError(f"❌ Label encoder not found at {ENCODER_PATH}")
        _label_encoder = joblib.load(ENCODER_PATH)
        print(f"[INFO] Label encoder loaded from {ENCODER_PATH}")
    return _label_encoder

# ---------------------------
# EMOTION PREDICTION
# ---------------------------
def predict_emotion(file_path):
    model = get_model()
    encoder = get_label_encoder()

    mel = extract_mel_spectrogram(file_path)
    if mel is None:
        return None

    preds = model.predict(mel)
    idx = np.argmax(preds, axis=1)[0]
    emotion = encoder.inverse_transform([idx])[0]
    confidence = float(np.max(preds))

    print(f"[RESULT] {emotion.upper()} ({confidence*100:.2f}%)")
    return emotion, confidence
