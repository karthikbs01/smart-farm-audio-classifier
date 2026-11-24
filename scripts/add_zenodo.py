"""Add verified Zenodo WAV recordings without changing the trained-model pipeline."""
import csv
import hashlib
import io
import json
import random
import re
import zipfile
import wave
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROVENANCE = ROOT / "metadata" / "provenance.csv"
COW_ARCHIVE = ROOT / "metadata" / "archives" / "CowRumIA-Dataset.zip"
MACHINE_ARCHIVE = ROOT / "metadata" / "archives" / "sound_data.zip"
EXPECTED_MD5 = {
    COW_ARCHIVE: "c4c0bf5809f3d4a91b62dfae5405f8d5",
    MACHINE_ARCHIVE: "4620deed17f596c564658b2637e6456d",
}
FIELDNAMES = [
    "category", "file", "dataset", "source_id", "source_group", "source_url",
    "title", "original_labels", "uploader", "license", "sha256",
    "duration_seconds", "sample_rate", "channels", "bytes", "verification",
]


def digest_file(path):
    hasher = hashlib.md5()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def inspect_audio(payload):
    with wave.open(io.BytesIO(payload)) as audio_file:
        rate, channels = audio_file.getframerate(), audio_file.getnchannels()
        if audio_file.getsampwidth() != 2 or audio_file.getcomptype() != "NONE":
            raise ValueError("Expected PCM16 WAV")
        duration = audio_file.getnframes() / rate
        audio = np.frombuffer(audio_file.readframes(audio_file.getnframes()), dtype="<i2")
        level = float(np.sqrt(np.mean(np.square(audio.astype(np.float64) / 32768))))
        return duration, rate, channels, level


def main():
    for archive, expected in EXPECTED_MD5.items():
        if digest_file(archive) != expected:
            raise ValueError(f"Archive checksum mismatch: {archive.name}")

    with PROVENANCE.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row["source_group"] = row.get("source_group") or row["dataset"] + ":" + row["source_id"]

    hashes = {row["sha256"] for row in rows}
    source_ids = {(row["dataset"], row["source_id"]) for row in rows}
    new = []

    with zipfile.ZipFile(COW_ARCHIVE) as archive:
        pool = []
        for name in archive.namelist():
            filename = Path(name).name
            if not name.lower().endswith(".wav") or not filename.startswith(("Posta", "Venaderos")):
                continue
            payload = archive.read(name)
            try:
                duration, rate, channels, level = inspect_audio(payload)
            except Exception:
                continue
            if not 0.25 <= duration <= 5.0 or level < 0.002:
                continue
            site = "Posta" if filename.startswith("Posta") else "Venaderos"
            pool.append((site, name, payload, duration, rate, channels))
        random.Random(42).shuffle(pool)
        quotas = {"Posta": 100, "Venaderos": 54}
        for site, name, payload, duration, rate, channels in pool:
            if quotas[site] == 0:
                continue
            sha = hashlib.sha256(payload).hexdigest()
            source_id = name.removeprefix("CowRumIA-Dataset/")
            if sha in hashes or ("CowRumIA", source_id) in source_ids:
                continue
            filename = "cowrumia_" + hashlib.sha1(source_id.encode()).hexdigest()[:12] + ".wav"
            destination = ROOT / "data" / "cow" / filename
            destination.write_bytes(payload)
            new.append({
                "category": "cow", "file": filename, "dataset": "CowRumIA",
                "source_id": source_id, "source_group": "CowRumIA:" + site,
                "source_url": "https://zenodo.org/records/20406266",
                "title": Path(name).name, "original_labels": Path(name).parts[1],
                "uploader": "Daniel Alejandro Tena Salas",
                "license": "https://creativecommons.org/licenses/by/4.0/",
                "sha256": sha, "duration_seconds": round(duration, 3),
                "sample_rate": rate, "channels": channels, "bytes": len(payload),
                "verification": "Farm-session vocalization; expert-labeled dataset; listening pending",
            })
            hashes.add(sha)
            source_ids.add(("CowRumIA", source_id))
            quotas[site] -= 1
        if any(quotas.values()):
            raise ValueError(f"Not enough accepted farm cow clips: {quotas}")

    with zipfile.ZipFile(MACHINE_ARCHIVE) as archive:
        for name in archive.namelist():
            if not Path(name).name.startswith("audio_") or not name.lower().endswith(".wav"):
                continue
            payload = archive.read(name)
            try:
                duration, rate, channels, level = inspect_audio(payload)
            except Exception:
                continue
            if duration < 1.0 or level < 0.001:
                continue
            sha = hashlib.sha256(payload).hexdigest()
            source_id = name.removeprefix("sound_data/")
            if sha in hashes or ("MowIT", source_id) in source_ids:
                continue
            parts = Path(name).parts
            filename = "mowit_" + hashlib.sha1(source_id.encode()).hexdigest()[:12] + ".wav"
            destination = ROOT / "data" / "agricultural_machinery" / filename
            destination.write_bytes(payload)
            new.append({
                "category": "agricultural_machinery", "file": filename,
                "dataset": "MowIT", "source_id": source_id,
                "source_group": "MowIT:" + parts[1] + "/" + parts[2],
                "source_url": "https://zenodo.org/records/7194547",
                "title": Path(name).name,
                "original_labels": "MowIT grass-cutting machine recording",
                "uploader": "André Baltazar",
                "license": "https://creativecommons.org/licenses/by/4.0/",
                "sha256": sha, "duration_seconds": round(duration, 3),
                "sample_rate": rate, "channels": channels, "bytes": len(payload),
                "verification": "Machine and collection documented; listening pending",
            })
            hashes.add(sha)
            source_ids.add(("MowIT", source_id))

    rows.extend(new)
    rows.sort(key=lambda row: (row["category"], row["dataset"], row["file"]))
    with PROVENANCE.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    print("Added", dict(Counter(row["category"] for row in new)))
    print("Total", dict(Counter(row["category"] for row in rows)))


if __name__ == "__main__":
    main()
