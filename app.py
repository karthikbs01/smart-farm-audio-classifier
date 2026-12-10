"""Local Streamlit dashboard for the Smart Agriculture audio classifier."""

import hashlib
import json
import mimetypes
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "model_wavlm"
SECURITY_RESULTS = ROOT / "security" / "results"
sys.path.insert(0, str(ROOT / "src"))

CLASS_NAMES = {
    "agricultural_machinery": "Agricultural machinery",
    "bird_sound": "Bird sound",
    "cow": "Cow vocalization",
    "dog_bark": "Dog bark",
    "human_voice": "Human voice",
}

# One correctly classified example per class from the saved test split.
DEMO_FILES = {
    "agricultural_machinery": "mowit_93decf3419ca.wav",
    "bird_sound": "fsd50k_216210.wav",
    "cow": "esc50_1-77160-A-3.wav",
    "dog_bark": "fsd50k_236030.wav",
    "human_voice": "fsd50k_236561.wav",
}
AUDIO_TYPES = ["wav", "flac", "ogg", "mp3", "m4a", "aiff", "aif"]
MAX_AUDIO_BYTES = 25 * 1024 * 1024

HERO = """
<style>
.block-container {max-width: 1240px; padding-top: 2.8rem; padding-bottom: 3rem;}
.farm-hero {
    color: #fff; border-radius: 1.2rem; padding: 2rem 2.4rem;
    margin-bottom: 1.25rem; border: 1px solid #164f37;
    background:
        repeating-radial-gradient(ellipse at 108% 155%, transparent 0 29px, #9fca8750 31px 32px, transparent 34px 44px),
        linear-gradient(118deg, #102e23 0%, #174c34 56%, #2a6241 100%);
}
.farm-hero .course {color: #d3ebba; font-size: .79rem; font-weight: 700; letter-spacing: .14em;}
.farm-hero h1 {color: #fff; margin: .35rem 0 .5rem; padding: 0; line-height: 1.06; font-size: clamp(2rem, 5vw, 3.35rem); letter-spacing: -.045em;}
.farm-hero p {color: #eef7e9; margin: 0; font-size: 1rem; line-height: 1.5; max-width: 38rem;}
[data-testid="stTabs"] button[role="tab"] {padding-inline: .9rem; font-weight: 700;}
[data-testid="stTabs"] [role="tabpanel"] {padding-top: .8rem;}
@media (max-width: 640px) {
    .block-container {padding-inline: .9rem;}
    .farm-hero {padding: 1.5rem;}
    [data-testid="stTabs"] button[role="tab"] {padding-inline: .45rem;}
}
</style>
<div class="farm-hero">
    <div class="course">SDP MICRO PROJECT</div>
    <h1>Smart Agriculture Audio</h1>
    <p>Identify farm sounds with WavLM and see how training-label integrity affects the classifier.</p>
</div>
"""


@st.cache_resource(show_spinner=False)
def inference_model():
    import joblib
    import torch

    from wavlm_utils import load_wavlm

    bundle = joblib.load(MODEL_DIR / "audio_classifier.joblib")
    if not torch.cuda.is_available():
        torch.set_num_threads(min(4, torch.get_num_threads()))
    extractor, encoder, device = load_wavlm()
    return bundle, extractor, encoder, device, Lock()


def classify_file(path):
    from audio_utils import load_audio
    from wavlm_utils import encode_waveforms

    waveform = load_audio(path)
    bundle, extractor, encoder, device, lock = inference_model()
    with lock:
        features = encode_waveforms([waveform], extractor, encoder, device)
        scores = bundle["classifier"].predict_proba(bundle["scaler"].transform(features))[0]
    labels = [bundle["labels"][index] for index in bundle["classifier"].classes_]
    return sorted(zip(labels, map(float, scores)), key=lambda item: item[1], reverse=True)


def prediction_card(scores):
    with st.container(border=True):
        st.markdown("#### Classification")
        label, confidence = scores[0]
        name, score = st.columns([3, 2])
        name.metric("Predicted class", CLASS_NAMES[label])
        score.metric("Top score", f"{confidence:.1%}")
        st.caption("Classifier scores for all five sound categories")
        for category, probability in scores:
            st.progress(probability, text=f"{CLASS_NAMES[category]} · {probability:.1%}")


def classify_clip(data, suffix, key, button_label):
    identity = (suffix, hashlib.sha256(data).hexdigest()) if data else None
    previous = st.session_state.get(key)
    if previous and previous[0] != identity:
        st.session_state.pop(key)

    too_large = bool(data and len(data) > MAX_AUDIO_BYTES)
    if too_large:
        st.warning("Use a recording under 25 MB.")

    if st.button(button_label, key=f"{key}_run", type="primary", disabled=not data or too_large):
        st.session_state.pop(key, None)
        try:
            with st.spinner("Classifying audio. The first run also loads WavLM."):
                with TemporaryDirectory(prefix="farm-audio-") as folder:
                    clip = Path(folder) / f"recording{suffix}"
                    clip.write_bytes(data)
                    scores = classify_file(clip)
            st.session_state[key] = (identity, scores)
        except (OSError, ValueError, RuntimeError, EOFError) as error:
            st.error(f"Classification failed. Check that the audio file can be decoded. {error}")

    if key in st.session_state:
        prediction_card(st.session_state[key][1])


def live_monitoring():
    st.subheader("Listen to your surroundings")
    with st.container(border=True):
        st.markdown("#### Microphone")
        st.write("Record a short sound, stop the recording, then classify the clip.")
        recording = st.audio_input("Record farm audio", sample_rate=16_000, key="farm_mic")
        data = recording.getvalue() if recording else None
        classify_clip(data, ".wav", "mic_prediction", "Classify recording")
    with st.expander("Continuous monitoring on this computer"):
        st.write("For a rolling microphone view, run the existing desktop monitor.")
        st.code(
            r".\.venv\Scripts\python.exe src/infer_live.py --model model_wavlm",
            language="powershell",
        )


def audio_classification():
    st.subheader("Classify an audio file")
    with st.container(border=True):
        source = st.radio("Audio source", ["Held-out demo", "Upload a file"], horizontal=True)
        data, suffix = None, ".wav"
        if source == "Held-out demo":
            label = st.selectbox("Demo recording", list(DEMO_FILES), format_func=CLASS_NAMES.get)
            sample = ROOT / "data" / label / DEMO_FILES[label]
            if sample.is_file():
                data = sample.read_bytes()
                st.audio(data, format="audio/wav")
                st.caption(f"Dataset label: {CLASS_NAMES[label]} · {sample.name}")
            else:
                st.warning("This recording is missing from the local dataset. Choose another clip or upload a file.")
        else:
            upload = st.file_uploader("Choose an audio file", type=AUDIO_TYPES)
            if upload is not None:
                data = upload.getvalue()
                suffix = Path(upload.name).suffix.lower()
                mime = mimetypes.guess_type(upload.name)[0]
                st.audio(data, format=mime or upload.type or "audio/wav")
        classify_clip(data, suffix, "file_prediction", "Classify audio")


@st.cache_resource
def evaluator_lock():
    return Lock()


def rerun_security_evaluation():
    with evaluator_lock():
        return subprocess.run(
            [sys.executable, "-m", "security.evaluate"], cwd=ROOT,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=300, check=False,
        )


def security_lab():
    st.subheader("Training-label integrity")
    with st.container(border=True):
        st.write("Compare the clean baseline, random training-label corruption, and SHA-256-backed provenance recovery on the same clean test split.")
        if st.button("Run security evaluation", type="primary"):
            with st.spinner("Verifying recordings and running the cached comparison."):
                try:
                    result = rerun_security_evaluation()
                except (OSError, subprocess.TimeoutExpired) as error:
                    st.error(f"The evaluation could not finish. {error}")
                else:
                    if result.returncode:
                        st.error("The evaluation failed. The last saved results are shown if available.")
                        with st.expander("Run output", expanded=True):
                            st.code(result.stderr or result.stdout, language="text")
                    else:
                        st.success("Evaluation finished. Results below reflect the latest run.")
                        with st.expander("Run output"):
                            st.code(result.stdout, language="text")

    try:
        with evaluator_lock():
            report = json.loads((SECURITY_RESULTS / "metrics.json").read_text(encoding="utf-8"))
            charts = {
                name: path.read_bytes()
                for name in ("comparison.png", "confusion_matrices.png")
                if (path := SECURITY_RESULTS / name).is_file()
            }
    except (OSError, ValueError) as error:
        st.warning(f"Saved results are unavailable. Run the evaluation to generate them. {error}")
        return

    variants = report["variants"]
    detection = report["detection"]
    st.caption(
        f"Saved evaluation · seed {report['seed']} · {report['split_counts']['test']} held-out clips · "
        f"{report['cached_embeddings_reused']} cached embeddings reused"
    )
    summary = st.columns(3)
    names = {"Baseline": "Baseline", "Label noise": "Poisoned (random labels)", "Defended": "Defended"}
    table = []
    for col, (variant, title) in zip(summary, names.items()):
        results = variants[variant]["test"]["classification_report"]
        macro = results["macro avg"]
        accuracy = f"{results['accuracy']:.2%}"
        with col:
            st.metric(title, accuracy, border=True)
        table.append({
            "Condition": title, "Accuracy": accuracy, "Macro precision": f"{macro['precision']:.4f}",
            "Macro recall": f"{macro['recall']:.4f}", "Macro F1": f"{macro['f1-score']:.4f}",
        })
    st.dataframe(table, hide_index=True, width="stretch")

    with st.container(border=True):
        st.markdown("#### Provenance detection")
        a, b, c, d = st.columns(4)
        a.metric("Detected", detection["true_positive"])
        b.metric("Missed", detection["false_negative"])
        c.metric("False positives", detection["false_positive"])
        d.metric("Clean labels accepted", detection["true_negative"])
        errors = variants["Label noise"]["new_errors_among_baseline_correct"]
        st.caption(
            f"Detection rate {detection['recall']:.1%} · False positive rate {detection['false_positive_rate']:.1%} · "
            f"Induced error rate {errors['rate']:.2%} ({errors['count']}/{errors['total']} previously correct clips)."
        )

    for name, heading in (
        ("comparison.png", "Held-out performance"),
        ("confusion_matrices.png", "Confusion matrices"),
    ):
        if name in charts:
            with st.container(border=True):
                st.markdown(f"#### {heading}")
                st.image(charts[name], width="stretch")


def main():
    st.set_page_config(page_title="Smart Agriculture Audio", layout="wide")
    st.markdown(HERO, unsafe_allow_html=True)
    live, audio, security = st.tabs(["Live Monitoring", "Audio Classification", "Security Lab"])
    with live:
        live_monitoring()
    with audio:
        audio_classification()
    with security:
        security_lab()


if __name__ == "__main__":
    main()
