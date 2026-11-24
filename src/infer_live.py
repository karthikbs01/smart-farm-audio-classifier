"""WavLM live farm-audio classifier with stable one-class-at-a-time bars."""
import argparse
import queue
import time
from collections import deque
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import sounddevice as sd
import torch

from audio_utils import SAMPLE_RATE, prepare_waveform
from wavlm_utils import encode_waveforms, load_wavlm

BACKGROUND_NAMES = {
    "background", "normal", "normal_background", "no_command", "noise", "silence"
}


def normalized_name(name):
    return name.strip().lower().replace("-", "_").replace(" ", "_")


def main():
    parser = argparse.ArgumentParser(
        description="Classify live microphone audio using WavLM Base Plus."
    )
    parser.add_argument("--model", default="model_wavlm")
    parser.add_argument("--window-seconds", type=float, default=2.0)
    parser.add_argument("--update-seconds", type=float, default=1.0)
    parser.add_argument("--confidence-threshold", type=float, default=0.50)
    parser.add_argument(
        "--min-margin",
        type=float,
        default=0.10,
        help="Top score must exceed the runner-up by this amount.",
    )
    parser.add_argument(
        "--confirm-count",
        type=int,
        default=2,
        help="Require the same class to pass the checks repeatedly.",
    )
    parser.add_argument("--device", type=int, default=None)
    parser.add_argument("--duration-seconds", type=float, default=None,
                        help="Stop automatically after this many seconds (useful for a short check).")
    args = parser.parse_args()

    if not 1 <= args.window_seconds <= 5:
        parser.error("--window-seconds must be between 1 and 5.")
    if args.update_seconds <= 0:
        parser.error("--update-seconds must be positive.")
    if not 0 <= args.confidence_threshold <= 1:
        parser.error("--confidence-threshold must be from 0 to 1.")
    if not 0 <= args.min_margin <= 1:
        parser.error("--min-margin must be from 0 to 1.")
    if args.confirm_count < 1:
        parser.error("--confirm-count must be at least 1.")
    if args.duration_seconds is not None and args.duration_seconds <= 0:
        parser.error("--duration-seconds must be positive.")

    model_path = Path(args.model) / "audio_classifier.joblib"
    if not model_path.exists():
        raise FileNotFoundError(
            f"{model_path} not found. Train the WavLM model first."
        )

    bundle = joblib.load(model_path)
    scaler = bundle["scaler"]
    classifier = bundle["classifier"]
    model_labels = list(bundle["labels"])

    bg_label = next(
        (
            label for label in model_labels
            if normalized_name(label) in BACKGROUND_NAMES
        ),
        "background",
    )
    command_labels = [label for label in model_labels if label != bg_label]

    # If the model has no background class yet, show a UI-only background
    # state for silence and uncertain audio.
    display_labels = command_labels + [bg_label]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading {bundle['feature_model']} on {device}.")
    print("Farm audio input uses the microphone. Quiet or uncertain audio shows Background.")
    extractor, wavlm, device = load_wavlm(device)

    window_size = int(args.window_seconds * SAMPLE_RATE)
    audio_buffer = np.zeros(window_size, dtype=np.float32)
    audio_queue = queue.Queue(maxsize=8)
    received = 0
    recent_scores = deque(maxlen=3)
    candidate_label = None
    candidate_count = 0
    active_label = bg_label

    def on_audio(indata, frames, time_info, status):
        if status:
            print(f"Audio input: {status}")

        chunk = indata[:, 0].copy()
        try:
            audio_queue.put_nowait(chunk)
        except queue.Full:
            # Discard old chunks so CPU inference doesn't drift behind live audio.
            try:
                audio_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                audio_queue.put_nowait(chunk)
            except queue.Full:
                pass

    plt.ion()
    fig, ax = plt.subplots(figsize=(8, max(4.0, len(display_labels) * 0.55)))
    fig.canvas.manager.set_window_title("WavLM Live Farm Audio Classifier")

    bar_container = ax.barh(
        display_labels,
        np.zeros(len(display_labels)),
        color="#3b82f6",
    )
    bars = dict(zip(display_labels, bar_container))
    bars[bg_label].set_width(1.0)

    ax.set_xlim(0, 1)
    ax.set_xlabel("Selected class score")
    ax.set_title("Background / normal")
    ax.invert_yaxis()
    fig.tight_layout()

    def set_active(label, score, title):
        nonlocal active_label
        active_label = label

        # Only the active class has a nonzero bar.
        for item_label, bar in bars.items():
            bar.set_width(float(score) if item_label == active_label else 0.0)

        ax.set_title(title)

    last_update = 0.0
    updates = 0

    try:
        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            callback=on_audio,
            device=args.device,
        ):
            stream_started = time.monotonic()
            print("Microphone stream opened at 16000 Hz, mono float32.", flush=True)
            while plt.fignum_exists(fig.number) and (
                args.duration_seconds is None
                or time.monotonic() - stream_started < args.duration_seconds
            ):
                try:
                    first_chunk = audio_queue.get(timeout=0.05)
                    pending = [first_chunk]

                    # Drain queued chunks so the rolling buffer uses recent audio.
                    while True:
                        try:
                            pending.append(audio_queue.get_nowait())
                        except queue.Empty:
                            break

                    for chunk in pending:
                        size = min(len(chunk), window_size)
                        audio_buffer = np.roll(audio_buffer, -size)
                        audio_buffer[-size:] = chunk[-size:]
                        received += size

                except queue.Empty:
                    pass

                now = time.monotonic()

                if (
                    received >= window_size
                    and now - last_update >= args.update_seconds
                ):
                    rms = float(np.sqrt(np.mean(np.square(audio_buffer))))

                    if rms < 0.004:
                        recent_scores.clear()
                        candidate_label = None
                        candidate_count = 0
                        set_active(
                            bg_label,
                            1.0,
                            "Background / normal — listening",
                        )
                    else:
                        waveform = prepare_waveform(audio_buffer, SAMPLE_RATE)
                        embedding = encode_waveforms(
                            [waveform], extractor, wavlm, device
                        )[0]

                        raw_scores = classifier.predict_proba(
                            scaler.transform([embedding])
                        )[0]
                        recent_scores.append(raw_scores)
                        scores = np.mean(np.stack(recent_scores), axis=0)

                        best_index = int(np.argmax(scores))
                        best_label = model_labels[best_index]
                        best_score = float(scores[best_index])
                        runner_up = float(np.partition(scores, -2)[-2])
                        margin = best_score - runner_up

                        passed = (
                            best_score >= args.confidence_threshold
                            and margin >= args.min_margin
                        )

                        if passed:
                            if candidate_label == best_label:
                                candidate_count += 1
                            else:
                                candidate_label = best_label
                                candidate_count = 1

                            if candidate_count >= args.confirm_count:
                                if normalized_name(best_label) in BACKGROUND_NAMES:
                                    set_active(
                                        bg_label,
                                        best_score,
                                        f"Background / normal ({best_score:.0%})",
                                    )
                                else:
                                    set_active(
                                        best_label,
                                        best_score,
                                        f"Detected: {best_label} ({best_score:.0%})",
                                    )
                            elif active_label == bg_label:
                                ax.set_title(
                                    f"Background / normal — checking {best_label}"
                                )
                        else:
                            candidate_label = None
                            candidate_count = 0

                            if active_label == bg_label:
                                set_active(
                                    bg_label,
                                    1.0,
                                    "Background / normal — listening",
                                )
                            # Keep the last confirmed command fixed until
                            # silence or another command is confidently confirmed.

                    fig.canvas.draw_idle()
                    fig.canvas.flush_events()
                    last_update = now
                    updates += 1

                plt.pause(0.01)
            print(f"Live capture complete: {received} samples received, {updates} inference updates.", flush=True)

    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        plt.close(fig)


if __name__ == "__main__":
    main()
