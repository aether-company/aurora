import os
from pathlib import Path
import tkinter as tk
from tkinter import filedialog

import numpy as np

from models.cnnxlstm import predict_emotion, load_artifacts

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def select_wav_file():
    """
    Open a dialog box to pick an audio file.
    Restrict to .wav files by default.
    """
    root = tk.Tk()
    root.withdraw()  # hide the root window
    root.update()

    file_path = filedialog.askopenfilename(
        title="Select an audio file to classify",
        initialdir=str(PROJECT_ROOT),
        filetypes=[("WAV files", "*.wav"), ("All files", "*.*")],
    )

    root.destroy()
    return file_path


def print_results_table(emotion: str, probs, classes):
    """
    Print a structured, sorted table of class probabilities.
    """
    probs = np.array(probs, dtype=float)
    percentages = probs * 100.0

    # Sort by confidence (descending)
    sorted_idx = np.argsort(percentages)[::-1]

    print("\n[RESULTS]")
    print("-" * 55)
    for idx in sorted_idx:
        label = str(classes[idx])
        pct = percentages[idx]
        print(f"{label.upper():<12} {pct:6.2f}%")
    print("-" * 55)

    top_idx = int(np.argmax(percentages))
    top_pct = percentages[top_idx]
    print(f"✅ PREDICTED EMOTION: {emotion.upper()} ({top_pct:.2f}%)\n")


def main():
    # Let user choose file via dialog
    selected = select_wav_file()
    if not selected:
        print("No file selected. Exiting.")
        return

    print(f"\nRunning CNN+LSTM model on: {selected}\n")

    # Load label encoder to get class names in correct order
    _, _, label_encoder, _ = load_artifacts()
    classes = label_encoder.classes_

    # Run model
    emotion, probs = predict_emotion(str(selected))

    # Pretty output
    print_results_table(emotion, probs, classes)


if __name__ == "__main__":
    main()
