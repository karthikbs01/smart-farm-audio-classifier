"""Evaluate training-label noise and provenance-based recovery on the saved split."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from train import arrays, cache_key, discover_data, split_examples

MODEL = ROOT / "model_wavlm"
PROVENANCE = ROOT / "metadata" / "provenance.csv"
PUBLISHED = ROOT / "results" / "training_info.json"
OUTPUT = ROOT / "security" / "results"
SEED = 42
NOISE_FRACTION = 0.10
VARIANTS = ("Baseline", "Label noise", "Defended")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() if sys.version_info >= (3, 11) else hash_stream(stream)


def hash_stream(stream):
    checksum = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        checksum.update(block)
    return checksum.hexdigest()


def read_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def verified_split():
    labels, examples = discover_data(ROOT / "data")
    splits = dict(zip(("train", "validation", "test"), split_examples(examples, SEED, PROVENANCE)))
    manifest = [
        (name, labels[label], path.parent.name, path.name)
        for name, items in splits.items() for path, label in items
    ]
    saved = [
        (row["split"], row["category"], Path(row["file"]).parent.name, Path(row["file"]).name)
        for row in read_rows(MODEL / "split_manifest.csv")
    ]
    if manifest != saved:
        raise ValueError("Current data does not reproduce the saved baseline split.")

    rows = read_rows(PROVENANCE)
    provenance = {(row["category"], row["file"]): row for row in rows}
    if len(provenance) != len(rows) or len(provenance) != len(examples):
        raise ValueError("Expected exactly one provenance row per recording.")

    trusted_by_hash = {}
    groups = {}
    for split, items in splits.items():
        for path, _ in items:
            row = provenance[(path.parent.name, path.name)]
            checksum = digest(path)
            if checksum != row["sha256"] or checksum in trusted_by_hash:
                raise ValueError(f"Checksum mismatch or duplicate recording: {path.name}")
            group = row["source_group"] or f"{row['dataset']}:{row['source_id']}"
            if groups.setdefault(group, split) != split:
                raise ValueError(f"Source group crosses splits: {group}")
            trusted_by_hash[checksum] = labels.index(row["category"])
    return labels, splits, trusted_by_hash


def fit_predict(x_fit, y_fit, x_evaluate, regularization):
    scaler = StandardScaler().fit(x_fit)
    classifier = LogisticRegression(
        C=regularization, max_iter=2000, class_weight="balanced",
        solver="lbfgs", random_state=SEED,
    )
    classifier.fit(scaler.transform(x_fit), y_fit)
    return classifier.predict(scaler.transform(x_evaluate))


def evaluate(y_true, predictions, labels):
    return {
        "classification_report": classification_report(
            y_true, predictions, labels=np.arange(len(labels)), target_names=labels,
            output_dict=True, zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(
            y_true, predictions, labels=np.arange(len(labels)),
        ).tolist(),
    }


def plot_results(results, labels):
    chart_labels = ["Machinery", "Bird", "Cow", "Dog", "Human"]
    if len(chart_labels) != len(labels):
        chart_labels = labels
    figure, axes = plt.subplots(1, len(VARIANTS), figsize=(13, 4), layout="constrained")
    for ax, variant in zip(axes, VARIANTS):
        matrix = np.asarray(results[variant]["test"]["confusion_matrix"])
        ConfusionMatrixDisplay(matrix, display_labels=chart_labels).plot(
            ax=ax, cmap="Blues", colorbar=False, xticks_rotation=35, im_kw={"vmin": 0, "vmax": 30},
        )
        ax.set_title(variant)
    figure.savefig(OUTPUT / "confusion_matrices.png", dpi=160)
    plt.close(figure)

    figure, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    positions = np.arange(4)
    for index, variant in enumerate(VARIANTS):
        report = results[variant]["test"]["classification_report"]
        values = [report["accuracy"], *(report["macro avg"][key] for key in ("precision", "recall", "f1-score"))]
        bars = ax.bar(positions + (index - 1) * 0.25, np.array(values) * 100, 0.25, label=variant)
        ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
    ax.set(ylim=(0, 110), ylabel="Held-out test score (%)", title="Effect of random training-label errors")
    ax.set_xticks(positions, ("Accuracy", "Precision", "Recall", "F1"))
    ax.legend(loc="lower right")
    figure.savefig(OUTPUT / "comparison.png", dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    labels, splits, trusted_by_hash = verified_split()
    cache_path = MODEL / "wavlm_embedding_cache.joblib"
    cache = joblib.load(cache_path)
    table = {}
    for items in splits.values():
        for path, _ in items:
            key = cache_key(path)
            if key not in cache:
                raise ValueError(f"Saved WavLM embedding missing for {path.name}.")
            table[str(path.resolve())] = cache[key]
    print(f"Verified provenance and reused {len(table)} WavLM embeddings.", flush=True)

    x_train, y_train = arrays(splits["train"], table)
    x_val, y_val = arrays(splits["validation"], table)
    x_test, y_test = arrays(splits["test"], table)
    published = json.loads(PUBLISHED.read_text(encoding="utf-8"))
    regularization = published["selected_C"]
    bundle = joblib.load(MODEL / "audio_classifier.joblib")
    if bundle["labels"] != labels:
        raise ValueError("Saved model and dataset class order differ.")
    saved_predictions = bundle["classifier"].predict(bundle["scaler"].transform(x_test))
    historical = evaluate(y_test, saved_predictions, labels)
    if historical["confusion_matrix"] != published["test_confusion_matrix"]:
        raise ValueError("Saved baseline did not reproduce the published confusion matrix.")

    rng = np.random.default_rng(SEED)
    changed = rng.choice(len(y_train), round(NOISE_FRACTION * len(y_train)), replace=False)
    noisy = y_train.copy()
    noisy[changed] = (noisy[changed] + rng.integers(1, len(labels), size=len(changed))) % len(labels)
    trusted = np.array([trusted_by_hash[digest(path)] for path, _ in splits["train"]])
    flagged = noisy != trusted
    truth = noisy != y_train
    repaired = np.where(flagged, trusted, noisy)
    tp = int(np.count_nonzero(flagged & truth))
    fp = int(np.count_nonzero(flagged & ~truth))
    fn = int(np.count_nonzero(~flagged & truth))
    tn = int(np.count_nonzero(~flagged & ~truth))

    results = {}
    test_predictions = {}
    with threadpool_limits(limits=2):
        for variant, training_labels in zip(VARIANTS, (y_train, noisy, repaired)):
            validation = fit_predict(x_train, training_labels, x_val, regularization)
            test = fit_predict(
                np.concatenate((x_train, x_val)), np.concatenate((training_labels, y_val)),
                x_test, regularization,
            )
            results[variant] = {
                "validation": evaluate(y_val, validation, labels),
                "test": evaluate(y_test, test, labels),
            }
            test_predictions[variant] = test
    if not np.array_equal(test_predictions["Baseline"], saved_predictions):
        raise ValueError("Clean refit disagrees with the saved baseline predictions.")
    correct = saved_predictions == y_test
    for variant in VARIANTS:
        induced = int(np.count_nonzero(correct & (test_predictions[variant] != y_test)))
        results[variant]["new_errors_among_baseline_correct"] = {
            "count": induced, "total": int(correct.sum()), "rate": induced / int(correct.sum()),
        }

    OUTPUT.mkdir(parents=True, exist_ok=True)
    report = {
        "seed": SEED,
        "training_label_noise": {"kind": "uniform random incorrect labels", "nominal_fraction": NOISE_FRACTION, "changed": int(len(changed))},
        "classes": labels,
        "split_counts": {name: len(items) for name, items in splits.items()},
        "regularization_C": regularization,
        "cached_embeddings_reused": len(table),
        "inputs_sha256": {
            path.name: digest(path)
            for path in (PROVENANCE, PUBLISHED, cache_path, MODEL / "split_manifest.csv", MODEL / "audio_classifier.joblib")
        },
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "scikit_learn": sklearn.__version__},
        "detection": {
            "true_positive": tp, "false_positive": fp, "false_negative": fn, "true_negative": tn,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn), "f1_score": 2 * tp / (2 * tp + fp + fn),
            "false_positive_rate": fp / (fp + tn),
        },
        "variants": results,
    }
    (OUTPUT / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    plot_results(results, labels)
    for variant, evaluation in results.items():
        test = evaluation["test"]["classification_report"]
        print(f"{variant}: test accuracy {test['accuracy']:.2%}, macro F1 {test['macro avg']['f1-score']:.3f}")
    print(f"Review: {tp} detected, {fn} missed, {fp} false positives, {tn} clean labels accepted.")


if __name__ == "__main__":
    main()
