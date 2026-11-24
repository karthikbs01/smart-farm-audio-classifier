"""WavLM Base Plus frozen embeddings shared by training and inference."""
import numpy as np
import torch
from transformers import AutoFeatureExtractor, AutoModel

from audio_utils import MAX_AUDIO_SECONDS, SAMPLE_RATE, prepare_waveform

MODEL_NAME = "microsoft/wavlm-base-plus"
EMBEDDING_SIZE = 1536  # 768-d mean pooling + 768-d standard-deviation pooling


def load_wavlm(device=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    extractor = AutoFeatureExtractor.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME).to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return extractor, model, device


def _output_lengths(input_lengths, model):
    lengths = input_lengths.clone()
    for kernel, stride in zip(model.config.conv_kernel, model.config.conv_stride):
        lengths = torch.div(lengths - kernel, stride, rounding_mode="floor") + 1
    return lengths.clamp(min=1)


def encode_waveforms(waveforms, extractor, model, device):
    """Batch waveform inputs and return one 1536-dimensional vector per clip."""
    clean = [prepare_waveform(audio, SAMPLE_RATE) for audio in waveforms]
    encoded = extractor(
        clean,
        sampling_rate=SAMPLE_RATE,
        padding=True,
        truncation=True,
        max_length=int(MAX_AUDIO_SECONDS * SAMPLE_RATE),
        return_attention_mask=True,
        return_tensors="pt",
    )
    input_values = encoded["input_values"].to(device)
    attention_mask = encoded.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)
        input_lengths = attention_mask.sum(dim=1)
    else:
        input_lengths = torch.full((input_values.shape[0],), input_values.shape[1], device=device)

    with torch.inference_mode():
        hidden = model(input_values=input_values, attention_mask=attention_mask).last_hidden_state
    hidden_lengths = _output_lengths(input_lengths, model).clamp(max=hidden.shape[1])
    embeddings = []
    for index, length in enumerate(hidden_lengths.tolist()):
        valid = hidden[index, :length]
        mean = valid.mean(dim=0)
        std = valid.std(dim=0, unbiased=False)
        embeddings.append(torch.cat((mean, std), dim=0))
    return torch.stack(embeddings).cpu().numpy().astype(np.float32)
