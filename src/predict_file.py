"""Classify one audio file using the saved WavLM + Logistic Regression model."""
import argparse
from pathlib import Path

import joblib
import torch

from audio_utils import load_audio
from wavlm_utils import encode_waveforms, load_wavlm


def main():
    parser = argparse.ArgumentParser(description="Predict a class for one audio recording.")
    parser.add_argument("audio", help="Path to a WAV, FLAC, OGG, MP3, M4A, or AIFF recording")
    parser.add_argument("--model", default="model_wavlm", help="Folder created by train.py")
    args = parser.parse_args()
    model_path = Path(args.model) / "audio_classifier.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"{model_path} not found. Train the WavLM model first.")
    bundle = joblib.load(model_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    extractor, wavlm, device = load_wavlm(device)
    embedding = encode_waveforms([load_audio(args.audio)], extractor, wavlm, device)[0]
    scores = bundle["classifier"].predict_proba(bundle["scaler"].transform([embedding]))[0]
    labels = bundle["labels"]
    ranked = sorted(zip(scores, labels), reverse=True)
    print(f"Prediction: {ranked[0][1]} ({ranked[0][0]:.1%})")
    for score, label in ranked:
        print(f"{label:24s} {score:6.1%}  {'█' * round(score * 30)}")


if __name__ == "__main__":
    main()
