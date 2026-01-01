# ==========================================================
# models/cnn/test_cnn.py
# CNN Emotion Recognition | Aurora Project
# Command: python -m models.cnn.test_cnn
# ==========================================================

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import sys
import tkinter as tk
from tkinter import filedialog
import numpy as np
from models.cnn import get_model, get_label_encoder, extract_mel_spectrogram


def ensure_mel_for_model(mel):
    """
    Make mel ready for prediction:
    - ensure it's a numpy array
    - add channel and batch dims if missing
    - cast to float32
    """
    if mel is None:
        return None

    if not isinstance(mel, np.ndarray):
        try:
            mel = np.array(mel)
        except Exception:
            return None

    # If 2D (freq, time) -> add channel and batch
    if mel.ndim == 2:
        mel = mel[np.newaxis, ..., np.newaxis]  # (1, freq, time, 1)
    # If 3D -> assume (freq, time, channels) -> add batch
    elif mel.ndim == 3:
        mel = np.expand_dims(mel, axis=0)  # (1, freq, time, channels)
    # If already 4D assume it has batch dimension

    # Ensure float32
    try:
        mel = mel.astype(np.float32)
    except Exception:
        mel = mel.astype(np.float32, copy=False)

    return mel


def safe_inverse_label(encoder, idx):
    """Try to get class name from encoder; fallback to classes_ or index string."""
    try:
        # sklearn LabelEncoder expects an array of encoded labels
        return encoder.inverse_transform([int(idx)])[0]
    except Exception:
        if hasattr(encoder, "classes_"):
            try:
                return encoder.classes_[int(idx)]
            except Exception:
                return str(idx)
        return str(idx)


def main():
    print("🎧 AURORA | CNN Emotion Recognition Test")
    print("---------------------------------------")

    # Initialize hidden Tkinter root
    root = tk.Tk()
    root.withdraw()

    # File picker
    print("📂 Please select a .wav file for prediction...")
    audio_path = filedialog.askopenfilename(
        title="Select an audio file",
        filetypes=[("Audio Files", "*.wav")]
    )

    if not audio_path:
        print("❌ No file selected. Exiting.")
        sys.exit(0)

    if not os.path.exists(audio_path):
        print(f"❌ File not found: {audio_path}")
        sys.exit(1)

    print(f"✅ Selected file: {os.path.basename(audio_path)}")

    # Load model + encoder
    try:
        model = get_model()
    except Exception as e:
        print("❌ Failed to load model:", str(e))
        sys.exit(1)

    try:
        encoder = get_label_encoder()
    except Exception as e:
        print("⚠️ Warning: failed to load label encoder:", str(e))
        encoder = None

    # Extract features
    try:
        mel = extract_mel_spectrogram(audio_path)
    except Exception as e:
        print("❌ Exception during feature extraction:", str(e))
        sys.exit(1)

    if mel is None:
        print("❌ Failed to process audio (extract_mel_spectrogram returned None).")
        sys.exit(1)

    # Make mel compatible with model input
    mel = ensure_mel_for_model(mel)
    if mel is None:
        print("❌ Mel spectrogram is invalid after processing.")
        sys.exit(1)

    # Predict
    try:
        preds = model.predict(mel, verbose=0)
    except Exception as e:
        print("❌ Model prediction failed:", str(e))
        sys.exit(1)

    # handle possible shapes: (1, n_classes) or (n_classes,)
    preds = np.asarray(preds)
    if preds.ndim == 2 and preds.shape[0] == 1:
        preds = preds[0]
    elif preds.ndim > 2:
        # try to flatten last dims if needed (not common)
        preds = preds.reshape(preds.shape[0], -1)
        preds = preds[0]

    if preds.ndim != 1:
        # As a last resort, try to squeeze
        preds = np.squeeze(preds)
    if preds.ndim != 1:
        print("❌ Unexpected prediction shape:", preds.shape)
        sys.exit(1)

    idx = int(np.argmax(preds))
    confidence = float(preds[idx])

    # Get emotion name robustly
    if encoder is not None:
        try:
            all_emotions = encoder.classes_
        except Exception:
            # fallback: try to inverse map range
            try:
                all_emotions = np.array([safe_inverse_label(encoder, i) for i in range(len(preds))])
            except Exception:
                all_emotions = np.array([f"class_{i}" for i in range(len(preds))])
    else:
        # no encoder available
        all_emotions = np.array([f"class_{i}" for i in range(len(preds))])

    emotion = safe_inverse_label(encoder, idx) if encoder is not None else all_emotions[idx]

    # Sort emotion probabilities descending
    sorted_indices = np.argsort(preds)[::-1]
    sorted_emotions = all_emotions[sorted_indices] if all_emotions is not None else np.array([f"class_{i}" for i in sorted_indices])
    sorted_probs = preds[sorted_indices]

    # Display results
    print("\n[RESULTS]")
    print("---------------------------------------")
    for emo, prob in zip(sorted_emotions, sorted_probs):
        try:
            label = str(emo).upper()
        except Exception:
            label = f"CLASS_{emo}"
        print(f"{label:<10} {prob*100:6.2f}%")
    print("---------------------------------------")
    print(f"✅ PREDICTED EMOTION: {str(emotion).upper()} ({confidence*100:.2f}%)")


if __name__ == "__main__":
    main()
