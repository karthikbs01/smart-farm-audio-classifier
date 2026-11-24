"""Shared waveform loading and preparation for training and live inference."""
from pathlib import Path

import librosa
import numpy as np

SAMPLE_RATE = 16_000
MAX_AUDIO_SECONDS = 5.0
MIN_AUDIO_SECONDS = 0.25
SUPPORTED_AUDIO = {".wav", ".flac", ".ogg", ".mp3", ".m4a", ".aiff", ".aif"}


def load_audio(path: str | Path, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Load an audio file as mono 16 kHz float audio."""
    audio, _ = librosa.load(str(path), sr=sample_rate, mono=True)
    if audio.size == 0:
        raise ValueError(f"Audio file is empty or unreadable: {path}")
    window = int(MAX_AUDIO_SECONDS * sample_rate)
    if audio.size > window:
        # Prefer the most active window when a labelled event occurs after
        # the beginning of a longer recording.
        hop = sample_rate // 2
        starts = list(range(0, audio.size - window + 1, hop))
        starts.append(audio.size - window)
        start = max(starts, key=lambda position: float(np.mean(
            np.square(audio[position:position + window])
        )))
        audio = audio[start:start + window]
    return prepare_waveform(audio, sample_rate)


def prepare_waveform(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Trim leading/trailing silence and bound duration for consistent embeddings."""
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if audio.size == 0:
        raise ValueError("Audio clip is empty.")
    audio = audio[: int(MAX_AUDIO_SECONDS * sample_rate)]
    trimmed, _ = librosa.effects.trim(audio, top_db=35)
    if trimmed.size:
        audio = trimmed
    minimum = int(MIN_AUDIO_SECONDS * sample_rate)
    if audio.size < minimum:
        audio = np.pad(audio, (0, minimum - audio.size))
    return audio.astype(np.float32, copy=False)
