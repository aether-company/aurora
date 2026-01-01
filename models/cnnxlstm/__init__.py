from pathlib import Path
import json
import pickle
import numpy as np
import librosa
from sklearn.preprocessing import StandardScaler, LabelEncoder
import tensorflow as tf


PROJECT_ROOT = Path(__file__).resolve().parents[2]  # go up: cnnxlstm -> models -> root
MODEL_DIR = PROJECT_ROOT / "models" / "cnnxlstm"


def load_feature_cfg():
    cfg_path = MODEL_DIR / "feature_cfg.json"
    with open(cfg_path, "r") as f:
        return json.load(f)


def load_artifacts():
    cfg = load_feature_cfg()

    with open(MODEL_DIR / "scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    with open(MODEL_DIR / "label_encoder.pkl", "rb") as f:
        label_encoder = pickle.load(f)

    model = tf.keras.models.load_model(MODEL_DIR / "emotion_cnnxlstm_model.keras")

    return model, scaler, label_encoder, cfg


def load_audio_fixed(path, sample_rate, duration):
    y, sr = librosa.load(path, sr=sample_rate, mono=True)
    target_len = int(sample_rate * duration)

    if len(y) > target_len:
        y = y[:target_len]
    elif len(y) < target_len:
        pad_width = target_len - len(y)
        y = np.pad(y, (0, pad_width), mode="constant")
    return y, sample_rate


def extract_mfcc(path, cfg):
    y, sr = load_audio_fixed(
        path,
        sample_rate=cfg["sample_rate"],
        duration=cfg["duration"],
    )
    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=cfg["n_mfcc"],
    )  # (n_mfcc, time)
    mfcc = mfcc.T  # (time, n_mfcc)

    max_len = cfg["max_len"]
    if mfcc.shape[0] > max_len:
        mfcc = mfcc[:max_len, :]
    elif mfcc.shape[0] < max_len:
        pad_width = max_len - mfcc.shape[0]
        mfcc = np.pad(mfcc, ((0, pad_width), (0, 0)), mode="constant")
    return mfcc


def preprocess_single_file(path):
    model, scaler, label_encoder, cfg = load_artifacts()

    mfcc = extract_mfcc(path, cfg)
    t_steps, n_features = mfcc.shape
    mfcc_flat = mfcc.reshape(-1, n_features)
    mfcc_scaled_flat = scaler.transform(mfcc_flat)
    mfcc_scaled = mfcc_scaled_flat.reshape(t_steps, n_features)

    x = mfcc_scaled[np.newaxis, ..., np.newaxis]  # (1, T, F, 1)
    return x, model, label_encoder


def predict_emotion(path):
    x, model, label_encoder = preprocess_single_file(path)
    probs = model.predict(x)[0]
    idx = int(np.argmax(probs))
    emotion = label_encoder.inverse_transform([idx])[0]
    return emotion, probs.tolist()
