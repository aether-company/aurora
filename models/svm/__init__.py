import os
import pickle
import numpy as np
import soundfile as sf
import librosa

# --- helper for dynamic n_fft selection ---
def _choose_stft_sizes(sig_len, sr):
    base_n_fft = 1024 if sr <= 22050 else 2048
    base_hop = base_n_fft // 4
    n_fft = int(min(max(256, base_n_fft), sig_len if sig_len > 0 else base_n_fft))
    hop = max(64, min(base_hop, n_fft // 2))
    return n_fft, hop

# --- main extractor ---
def extract_features(file_path, cfg):
    try:
        y, sr = sf.read(file_path, dtype="float32", always_2d=False)
        if isinstance(y, np.ndarray) and y.ndim == 2:
            y = y.mean(axis=1)
        if y is None or y.size == 0:
            return None
        if sr != cfg["target_sr"]:
            y = librosa.resample(y, orig_sr=sr, target_sr=cfg["target_sr"])
            sr = cfg["target_sr"]
        y, _ = librosa.effects.trim(y, top_db=cfg["top_db_trim"])
        if y.size < int(cfg["min_duration"] * sr):
            return None
        if np.max(np.abs(y)) > 0:
            y = y / np.max(np.abs(y))
        n_fft, hop_length = _choose_stft_sizes(len(y), sr)
        feats = []

        # MFCC (mean + std)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=cfg["n_mfcc"], n_fft=n_fft, hop_length=hop_length)
        feats.append(np.mean(mfcc, axis=1))
        feats.append(np.std(mfcc, axis=1))

        # Chroma (mean + std)
        if cfg.get("use_chroma", True):
            S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length))
            chroma = librosa.feature.chroma_stft(S=S, sr=sr)
            feats.append(np.mean(chroma, axis=1))
            feats.append(np.std(chroma, axis=1))

        # Mel-spectrogram (mean only)
        if cfg.get("use_mel", True):
            mel = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=cfg["n_mels"])
            mel_db = librosa.power_to_db(mel, ref=np.max)
            feats.append(np.mean(mel_db, axis=1))

        feature_vector = np.concatenate([np.ravel(f) for f in feats]).astype(np.float32)
        return feature_vector

    except Exception as e:
        print(f"⚠️ Error in feature extraction: {e}")
        return None

class SVMPredictor:
    def __init__(self, model_dir):
        self.model_dir = model_dir
        self._load()

    def _load(self):
        with open(os.path.join(self.model_dir, "svm_emotion_model.pkl"), "rb") as f:
            self.model = pickle.load(f)
        with open(os.path.join(self.model_dir, "scaler.pkl"), "rb") as f:
            self.scaler = pickle.load(f)
        with open(os.path.join(self.model_dir, "label_encoder.pkl"), "rb") as f:
            self.encoder = pickle.load(f)
        with open(os.path.join(self.model_dir, "feature_cfg.pkl"), "rb") as f:
            self.cfg = pickle.load(f)

    def predict(self, file_path, top_k=3):
        feats = extract_features(file_path, self.cfg)
        if feats is None:
            print("❌ Could not extract features.")
            return None
        feats = feats.reshape(1, -1)
        feats_sc = self.scaler.transform(feats)
        pred = self.model.predict(feats_sc)
        label = self.encoder.inverse_transform(pred)[0]
        proba = None
        try:
            proba = self.model.predict_proba(feats_sc)[0]
        except Exception:
            pass
        print(f"🎤 Prediction: {label}")
        if proba is not None:
            idxs = np.argsort(proba)[::-1][:top_k]
            for i in idxs:
                lbl = self.encoder.inverse_transform([i])[0]
                print(f"   {lbl:<10} : {proba[i]*100:5.2f}%")
        return label


def load_svm_model():
    model_dir = os.path.join(os.path.dirname(__file__))
    return SVMPredictor(model_dir)
