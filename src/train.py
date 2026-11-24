"""Train a WavLM Base Plus + Logistic Regression audio classifier."""
import argparse
import csv
import hashlib
import json
import random
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, confusion_matrix, log_loss
from sklearn.preprocessing import StandardScaler

from audio_utils import SAMPLE_RATE, SUPPORTED_AUDIO, load_audio
from wavlm_utils import EMBEDDING_SIZE, MODEL_NAME, encode_waveforms, load_wavlm


def discover_data(root: Path):
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset folder does not exist: {root}")
    class_dirs = sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))
    if len(class_dirs) < 2:
        raise ValueError("Create at least two class subfolders inside the dataset folder.")
    labels, examples = [p.name for p in class_dirs], []
    for label_id, folder in enumerate(class_dirs):
        files = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_AUDIO)
        if len(files) < 3:
            raise ValueError(f"Class '{folder.name}' needs at least 3 audio files for train/validation/test splits; found {len(files)}.")
        examples.extend((path, label_id) for path in files)
    return labels, examples


def split_examples(examples, seed, provenance_file=None):
    """Create a deterministic per-class split while keeping source groups intact."""
    rng = random.Random(seed)
    source_groups = {}
    if provenance_file and provenance_file.exists():
        with provenance_file.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                key = (row["category"], row["file"])
                source_groups[key] = row.get("source_group") or row["dataset"] + ":" + row["source_id"]
    train, validation, test = [], [], []
    for class_id in sorted({label_id for _, label_id in examples}):
        items = [item for item in examples if item[1] == class_id]
        grouped = {}
        for item in items:
            path = item[0]
            group = source_groups.get((path.parent.name, path.name), str(path.resolve()))
            grouped.setdefault(group, []).append(item)
        if len(grouped) < 3:
            raise ValueError(f"Class '{items[0][0].parent.name}' needs three distinct source groups.")
        groups = list(grouped.values())
        rng.shuffle(groups)
        target = max(1, round(len(items) * 0.15))
        large = [group for group in groups if len(group) > target]
        remaining = [group for group in groups if len(group) <= target]
        train.extend(item for group in large for item in group)
        for destination in (validation, test):
            while remaining and (len([item for item in destination if item[1] == class_id]) < target or not any(item[1] == class_id for item in destination)):
                destination.extend(remaining.pop())
        train.extend(item for group in remaining for item in group)
    rng.shuffle(train)
    rng.shuffle(validation)
    rng.shuffle(test)
    return train, validation, test


def cache_key(path: Path):
    stat = path.stat()
    value = f"{MODEL_NAME}|{path.resolve()}|{stat.st_size}|{stat.st_mtime_ns}|{SAMPLE_RATE}|{EMBEDDING_SIZE}"
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def build_embedding_table(examples, cache_file, extractor, model, device, batch_size):
    cache = joblib.load(cache_file) if cache_file.exists() else {}
    pending = [(path, label, cache_key(path)) for path, label in examples if cache_key(path) not in cache]
    print(f"WavLM features: {len(examples) - len(pending)} cached, {len(pending)} to extract.")
    for start in range(0, len(pending), batch_size):
        batch = pending[start:start + batch_size]
        waveforms = [load_audio(path) for path, _, _ in batch]
        vectors = encode_waveforms(waveforms, extractor, model, device)
        for (_, _, key), vector in zip(batch, vectors):
            cache[key] = vector
        joblib.dump(cache, cache_file)
        done = min(start + len(batch), len(pending))
        print(f"  Extracted {done}/{len(pending)} new recordings")
    return {str(path.resolve()): cache[cache_key(path)] for path, _ in examples}


def arrays(items, table):
    return np.stack([table[str(path.resolve())] for path, _ in items]), np.asarray([label for _, label in items], dtype=np.int64)


def make_plots(output_dir, labels, selection, final_metrics, y_test, test_predictions):
    c_values = [row["C"] for row in selection]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].semilogx(c_values, [row["validation_accuracy"] for row in selection], marker="o")
    axes[0].set(title="Validation accuracy by Logistic Regression C", xlabel="C (regularization)", ylabel="Accuracy", ylim=(0, 1.05))
    axes[0].grid(True, alpha=0.3)
    axes[1].semilogx(c_values, [row["validation_log_loss"] for row in selection], marker="o", color="#d97706")
    axes[1].set(title="Validation log loss by Logistic Regression C", xlabel="C (regularization)", ylabel="Log loss")
    axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "validation_accuracy_loss.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    splits = ["train", "validation", "test"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    axes[0].bar(splits, [final_metrics[name]["accuracy"] for name in splits], color=["#60a5fa", "#34d399", "#f59e0b"])
    axes[0].set(title="Final accuracy by split", ylabel="Accuracy", ylim=(0, 1.05))
    axes[1].bar(splits, [final_metrics[name]["log_loss"] for name in splits], color=["#60a5fa", "#34d399", "#f59e0b"])
    axes[1].set(title="Final log loss by split", ylabel="Log loss")
    fig.tight_layout()
    fig.savefig(output_dir / "accuracy_loss_summary.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    matrix = confusion_matrix(y_test, test_predictions, labels=list(range(len(labels))))
    display = ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=labels)
    fig, ax = plt.subplots(figsize=(max(6, len(labels) * 1.2), max(5, len(labels))))
    display.plot(ax=ax, cmap="Blues", values_format="d", xticks_rotation=45, colorbar=False)
    ax.set_title("Held-out Test Confusion Matrix")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def evaluate(classifier, X, y, class_ids):
    probs = classifier.predict_proba(X)
    return {
        "accuracy": float(accuracy_score(y, probs.argmax(axis=1))),
        "log_loss": float(log_loss(y, probs, labels=class_ids)),
    }


def main():
    started = time.perf_counter()
    parser = argparse.ArgumentParser(description="Train WavLM embeddings with a fast Logistic Regression classifier.")
    parser.add_argument("--data", default="data", help="Dataset root, one immediate folder per class")
    parser.add_argument("--output", default="model_wavlm", help="Where to save model, cache, and reports")
    parser.add_argument("--feature-batch-size", type=int, default=4, help="Audio clips per WavLM feature batch")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force-features", action="store_true", help="Recompute cached WavLM features")
    args = parser.parse_args()
    if args.feature_batch_size < 1:
        parser.error("--feature-batch-size must be positive.")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_file = output_dir / "wavlm_embedding_cache.joblib"
    if args.force_features and cache_file.exists():
        cache_file.unlink()

    labels, examples = discover_data(Path(args.data))
    train_items, val_items, test_items = split_examples(examples, args.seed, Path(args.data).resolve().parent / "metadata" / "provenance.csv")
    with (output_dir / "split_manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["split", "category", "file"])
        for split_name, items in (("train", train_items), ("validation", val_items), ("test", test_items)):
            writer.writerows((split_name, labels[label], str(path.resolve())) for path, label in items)
    print(f"Classes ({len(labels)}): {', '.join(labels)}")
    print(f"Clips: {len(examples)} total | {len(train_items)} train | {len(val_items)} validation | {len(test_items)} test")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading frozen {MODEL_NAME} on {device}; first run downloads its weights.")
    extractor, wavlm, device = load_wavlm(device)
    table = build_embedding_table(examples, cache_file, extractor, wavlm, device, args.feature_batch_size)
    del wavlm
    if device.type == "cuda":
        torch.cuda.empty_cache()

    X_train, y_train = arrays(train_items, table)
    X_val, y_val = arrays(val_items, table)
    X_test, y_test = arrays(test_items, table)
    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)
    class_ids = np.arange(len(labels))

    c_grid = [0.01, 0.1, 1.0, 10.0, 100.0]
    selection = []
    for c_value in c_grid:
        candidate = LogisticRegression(
            C=c_value,
            max_iter=2000,
            class_weight="balanced",
            solver="lbfgs",
            random_state=args.seed,
        )
        candidate.fit(X_train_s, y_train)
        metrics = evaluate(candidate, X_val_s, y_val, class_ids)
        selection.append({"C": c_value, "validation_accuracy": metrics["accuracy"], "validation_log_loss": metrics["log_loss"]})
        print(f"C={c_value:g} | validation accuracy {metrics['accuracy']:.1%} | validation log loss {metrics['log_loss']:.4f}")

    best_index = max(range(len(selection)), key=lambda i: (selection[i]["validation_accuracy"], -selection[i]["validation_log_loss"]))
    best_c = c_grid[best_index]
    X_fit = np.concatenate((X_train, X_val), axis=0)
    y_fit = np.concatenate((y_train, y_val), axis=0)
    final_scaler = StandardScaler().fit(X_fit)
    classifier = LogisticRegression(C=best_c, max_iter=2000, class_weight="balanced", solver="lbfgs", random_state=args.seed)
    classifier.fit(final_scaler.transform(X_fit), y_fit)
    selected_validation = selection[best_index]
    final_metrics = {
        "train": evaluate(classifier, final_scaler.transform(X_train), y_train, class_ids),
        # Keep validation metrics from model selection before the final train+validation refit.
        "validation": {
            "accuracy": selected_validation["validation_accuracy"],
            "log_loss": selected_validation["validation_log_loss"],
        },
        "test": evaluate(classifier, final_scaler.transform(X_test), y_test, class_ids),
    }
    test_probabilities = classifier.predict_proba(final_scaler.transform(X_test))
    test_predictions = test_probabilities.argmax(axis=1)

    joblib.dump({
        "scaler": final_scaler,
        "classifier": classifier,
        "labels": labels,
        "feature_model": MODEL_NAME,
        "embedding_size": EMBEDDING_SIZE,
        "sample_rate": SAMPLE_RATE,
    }, output_dir / "audio_classifier.joblib")
    (output_dir / "labels.json").write_text(json.dumps(labels, indent=2) + "\n", encoding="utf-8")
    report = {
        "feature_model": MODEL_NAME,
        "embedding_size": EMBEDDING_SIZE,
        "embedding_method": "concatenated temporal mean and standard deviation of last hidden states",
        "classes": labels,
        "selected_C": best_c,
        "metrics": final_metrics,
        "validation_C_search": selection,
        "split_counts": {"train": len(train_items), "validation": len(val_items), "test": len(test_items)},
        "split_counts_by_class": {
            split_name: {label: sum(item[1] == class_id for item in items) for class_id, label in enumerate(labels)}
            for split_name, items in (("train", train_items), ("validation", val_items), ("test", test_items))
        },
        "test_classification_report": classification_report(y_test, test_predictions, labels=class_ids, target_names=labels, output_dict=True, zero_division=0),
        "test_confusion_matrix": confusion_matrix(y_test, test_predictions, labels=class_ids).tolist(),
        "training_duration_seconds": round(time.perf_counter() - started, 3),
    }
    (output_dir / "training_info.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    make_plots(output_dir, labels, selection, final_metrics, y_test, test_predictions)
    print(f"Saved WavLM + Logistic Regression model to {output_dir.resolve()}")
    print(f"Held-out test accuracy: {final_metrics['test']['accuracy']:.1%} | test log loss: {final_metrics['test']['log_loss']:.4f}")
    print(f"Training duration: {report['training_duration_seconds']:.1f} seconds")
    print("Cached embeddings will be reused on the next run unless files change or --force-features is passed.")
    print("For a fair score, record separate samples across speakers, distances, microphones, and noise conditions.")


if __name__ == "__main__":
    main()
