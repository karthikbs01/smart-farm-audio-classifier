<h1 align="center">🌾 Smart Farm Audio Classifier</h1>

<p align="center">
  Classify farm sounds from an audio file or a live microphone.
</p>

<p align="center">
  <img alt="Python 3.10" src="https://img.shields.io/badge/Python-3.10-3776AB?logo=python&amp;logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-WavLM-EE4C2C?logo=pytorch&amp;logoColor=white">
  <img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-Logistic%20Regression-F7931E?logo=scikitlearn&amp;logoColor=white">
  <img alt="Held-out test accuracy 86.4%" src="https://img.shields.io/badge/Test%20accuracy-86.4%25-2e7d32">
</p>

## Overview

This project adapts an SDP audio classification system to recognize **agricultural machinery, bird sounds, cow vocalizations, dog barks, and human voices**. It combines a frozen WavLM Base Plus encoder with a small Logistic Regression classifier.

- **File prediction** ranks all five classes for a compatible audio recording.
- **Live microphone mode** updates a chart from a rolling audio window and uses confidence thresholds to handle silence and uncertain scores.
- **Training and evaluation** use source groups from local provenance to keep related recordings together within each class split. The recorded run had zero group overlap across splits.

## 🧠 Model workflow

```mermaid
flowchart LR
    A["Audio file or microphone"] --> B["16 kHz mono waveform<br/>up to 5 seconds"]
    B --> C["Frozen WavLM Base Plus"]
    C --> D["Mean and standard deviation pooling<br/>1,536 features"]
    D --> E["StandardScaler"]
    E --> F["Logistic Regression"]
    F --> G["Five class probabilities"]
```

File preprocessing selects the highest-energy five-second window for longer clips and trims silence. During training, the validation split selects the regularization strength. The scaler and classifier are then refitted on training plus validation data before one evaluation on the held-out test split.

## 📊 Dataset and evaluation

The recorded run used **975 WAV recordings** with a seed-42 split.

| Class | Recordings | Train | Validation | Test | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Agricultural machinery | 175 | 122 | 27 | 26 | 0.852 | 0.885 | 0.868 |
| Bird sound | 200 | 140 | 30 | 30 | 0.846 | 0.733 | 0.786 |
| Cow | 200 | 154 | 30 | 16 | 0.800 | 0.750 | 0.774 |
| Dog bark | 200 | 140 | 30 | 30 | 0.931 | 0.900 | 0.915 |
| Human voice | 200 | 140 | 30 | 30 | 0.857 | 1.000 | 0.923 |
| **Total** | **975** | **696** | **147** | **132** | | | |

**Held-out accuracy was 86.4% (114 of 132).** Macro F1 was **0.853**. The selected model used `C=0.01` and achieved 89.8% validation accuracy during model selection. [Full evaluation metrics](results/training_info.json) · [Split accuracy and loss](results/accuracy_loss_summary.png) · [Validation curves](results/validation_accuracy_loss.png)

<p align="center">
  <img src="results/confusion_matrix.png" alt="Held-out confusion matrix with actual classes in rows and predictions in columns" width="560">
</p>

The cow test set contains 16 clips. Some labels were confirmed through source metadata and still await listening review. Energy-based windowing can select another sound in a mixed recording. The live background state is based on thresholds, and performance on independent farm deployments remains unmeasured.

## Getting started

Use Git and Python 3.10. Open PowerShell and run the following from the folder where you want the repository.

```powershell
git clone https://github.com/karthikbs01/smart-farm-audio-classifier.git
cd smart-farm-audio-classifier
py -3.10 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r requirements.txt
```

The repository includes the fitted scaler and classifier in `model_wavlm/audio_classifier.joblib` (about 98 KiB). The first training or inference run fetches the [WavLM Base Plus encoder](https://huggingface.co/microsoft/wavlm-base-plus) from Hugging Face if it is missing from your cache. The encoder weights are about 360 MiB. File and microphone inference use the included classifier with your own audio.

### Launch the local dashboard

After installing the requirements above, run this from the repository root in PowerShell.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local address printed by Streamlit (normally http://127.0.0.1:8501).

- **Live Monitoring** records a short clip in the browser after you grant microphone access. Stop and classify the recording to see five scores. Use the desktop monitor below for continuous updates.
- **Audio Classification** plays and classifies uploaded audio or one of five curated examples from the original held-out test split. Demo clips use the original local WAV files in the table below. These examples were selected for the demo. The full test results above describe the broader holdout.
- **Security Lab** opens with the saved baseline, random training-label corruption, and provenance-recovery results. Select **Run security evaluation** to repeat the existing cached experiment. The run fits comparison classifiers in memory and refreshes the metrics and charts. It requires the original local audio, provenance CSV, saved split manifest, and embedding cache.

| Demo category | Local recording | Verified top score |
| --- | --- | --- |
| Agricultural machinery | `data/agricultural_machinery/mowit_93decf3419ca.wav` | 99.7% |
| Bird sound | `data/bird_sound/fsd50k_216210.wav` | 97.0% |
| Cow vocalization | `data/cow/esc50_1-77160-A-3.wav` | 98.6% |
| Dog bark | `data/dog_bark/fsd50k_236030.wav` | 99.0% |
| Human voice | `data/human_voice/fsd50k_236561.wav` | 99.6% |

The dashboard loads the saved classifier and WavLM encoder on the first prediction and reuses them for subsequent requests. Run one demo clip before presenting to warm up the model. The local demo audio, provenance, manifest and embedding cache are excluded from Git. On a fresh clone, use the upload option until the original assets are available. [Dataset preparation and source licences](DATASET_REPORT.md)

### Predict an audio file

Run the command from the repository root. Replace the example argument with the path to your recording.

```powershell
& $python src/predict_file.py 'data\dog_bark\fsd50k_50612.wav' --model model_wavlm
```

### Run live microphone classification

Use a local microphone and a graphical desktop session. The default stream uses 16 kHz mono audio. Close the plot or press Ctrl+C to stop.

```powershell
& $python src/infer_live.py --model model_wavlm --window-seconds 2 --update-seconds 1
```

Use `& $python -m sounddevice` to list device IDs and pass the selected ID with `--device`. Add `--duration-seconds 4` for a bounded microphone check.

### Training

Prepare local, licensed audio under `data/`, with one folder for each class name shown below. For source-aware evaluation, place `metadata/provenance.csv` alongside `data/` in the repository root. Use columns `category,file,dataset,source_id,source_group`, with one row per file. Give recordings from the same source the same group and keep each group within a single category for this trainer. Supply at least three distinct source groups per class, including enough independent groups for validation and test.

The published metrics describe the original curated collection. A fresh clone can train on a collection you prepare from the sources below. Exact reproduction requires the original files, grouping, and seed.

```powershell
& $python src/train.py --data data --output model_retrained --feature-batch-size 4 --seed 42
```

This saves a new classifier, metrics, plots, split manifest, and embedding cache under `model_retrained/`. Use `--model model_retrained` in either inference command to load that classifier.

## Security evaluation

The SDP military audio demo presented the same trained CNN with an altered output-label map and let the operator return to the trusted mode. The original WavLM audio subproject provided clean training and evaluation. The SDP bundle also included a standalone SHA-256 hashing utility. This project evaluates training-label integrity with random annotation errors and SHA-256-backed provenance, keeping the WavLM encoder frozen and refitting the same Logistic Regression classifier.

From the repository root in PowerShell, run the full local evaluation in one command:

```powershell
.\.venv\Scripts\python.exe -m security.evaluate
```

The evaluator requires the original local audio, provenance CSV, saved split manifest, and matching WavLM embedding cache. It verified the SHA-256 of all 975 recordings, confirmed that no recorded source group crossed splits, and reused all 975 embeddings. The saved split has 696 training, 147 validation, and 132 test recordings. Seed 42 selects a 10% training-label noise case (70 labels). Validation and test labels stay clean. The defence checks each training label against the category recorded for its audio checksum and restores disagreements before refitting.

| Model | Test accuracy | Macro precision | Macro recall | Macro F1 |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 86.36% | 0.8572 | 0.8536 | 0.8532 |
| Random label noise | 85.61% | 0.8482 | 0.8528 | 0.8486 |
| Defended | 86.36% | 0.8572 | 0.8536 | 0.8532 |

Random label noise caused **4 new errors among the 114 baseline-correct test items (3.51%)**. This measures induced errors for an untargeted stress test. The defence detected and corrected **70 of 70** injected label errors, with **0 false positives among 626** clean training labels. Recovery assumes the provenance manifest is trusted. These detection rates describe this injected fixture and do not measure the accuracy of original dataset annotations.

[Metrics and input fingerprints](security/results/metrics.json) · [Comparison chart](security/results/comparison.png) · [Test confusion matrices](security/results/confusion_matrices.png)

## Project structure

```text
├── src/
│   ├── audio_utils.py        # Waveform preprocessing
│   ├── wavlm_utils.py        # Frozen WavLM embeddings
│   ├── train.py             # Training and evaluation
│   ├── predict_file.py      # File inference
│   └── infer_live.py        # Microphone inference
├── scripts/                 # Dataset preparation utilities
├── model_wavlm/
│   └── audio_classifier.joblib
├── results/                 # Published metrics and plots
├── DATASET_REPORT.md
├── requirements.txt
├── data/                    # Local audio, supplied for training
│   ├── agricultural_machinery/
│   ├── bird_sound/
│   ├── cow/
│   ├── dog_bark/
│   └── human_voice/
└── metadata/                # Local provenance and source metadata
```

## Dataset sources and acknowledgements

| Source | Recordings | Contribution |
| --- | ---: | --- |
| [FSD50K](https://zenodo.org/records/4060432) | 630 | General labels, cow recordings, and tractor recordings |
| [ESC-50](https://github.com/karolpiczak/ESC-50) | 20 | Cow vocalizations |
| [CowRumIA](https://zenodo.org/records/20406266) | 154 | Farm-session cattle vocalizations |
| [MowIT](https://zenodo.org/records/7194547) | 31 | Agricultural robot recording events |
| [Freesound](https://freesound.org/) | 140 | Machinery recordings |

Thanks to the original SDP Audio Classification System, the Microsoft WavLM team, and the dataset authors and recordists. Obtain recordings from their original sources and follow per-recording licence and attribution terms. The preparation scripts use local source metadata and archives. Freesound collection also requires FFmpeg and a locally configured `FREESOUND_API_KEY`. [Dataset preparation report](DATASET_REPORT.md)
