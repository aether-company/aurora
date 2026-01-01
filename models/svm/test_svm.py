# ==========================================================
# models/svm/test_svm.py
# SVM Emotion Recognition | Aurora Project
# Command: python -m models.svm.test_svm
# ==========================================================

import os
import sys
import numpy as np
import tkinter as tk
from tkinter import filedialog
from models.svm import load_svm_model, extract_features  # ✅ added extractor import

def main():
    print("🎧 AURORA | SVM Emotion Recognition Test")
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

    # Handle cancel / invalid path
    if not audio_path:
        print("❌ No file selected. Exiting.")
        sys.exit(0)
    if not os.path.exists(audio_path):
        print(f"❌ File not found: {audio_path}")
        sys.exit(1)

    print(f"✅ Selected file: {os.path.basename(audio_path)}")

    # Load model
    svm = load_svm_model()

    # Extract & preprocess features
    feats = extract_features(audio_path, svm.cfg)
    if feats is None:
        print("❌ Could not extract features.")
        sys.exit(1)

    feats = feats.reshape(1, -1)
    feats_sc = svm.scaler.transform(feats)

    # Predict
    pred = svm.model.predict(feats_sc)
    label = svm.encoder.inverse_transform(pred)[0]

    # Probabilities (if supported)
    try:
        proba = svm.model.predict_proba(feats_sc)[0]
    except Exception:
        proba = None

    print("\n[RESULTS]")
    print("---------------------------------------")

    if proba is not None:
        idxs = np.argsort(proba)[::-1]
        for i in idxs:
            lbl = svm.encoder.inverse_transform([i])[0]
            print(f"{lbl.upper():<10} {proba[i]*100:6.2f}%")
        print("---------------------------------------")
        print(f"✅ PREDICTED EMOTION: {label.upper()} ({proba[idxs[0]]*100:.2f}%)")
    else:
        print(f"✅ PREDICTED EMOTION: {label.upper()}")
        print("(⚠️ Probability estimates unavailable — model may not support predict_proba)")

if __name__ == "__main__":
    main()
