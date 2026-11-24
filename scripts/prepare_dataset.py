"""Fetch selected public clips and record their provenance. Run with the SDP venv."""
import csv
import hashlib
import json
import re
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
META = ROOT / "metadata"
FSD_BASE = "https://huggingface.co/datasets/Fhrozen/FSD50k/resolve/main/clips/dev"
ESC_BASE = "https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio"
FIELDS = ["category", "file", "dataset", "source_id", "source_url", "title",
          "original_labels", "uploader", "license", "sha256", "duration_seconds",
          "sample_rate", "channels", "bytes", "verification"]
AGRICULTURAL_IDS = {"162188", "165167", "256808", "333999"}
COW_WORDS = re.compile(r"\b(cow|cows|moo|moos|mooing|moan|bull|bovine|cattle)\b", re.I)
COW_REJECT = re.compile(r"cowbell|munch|breath|pastur|stampede|dance|horses|milking", re.I)


def select():
    rows = list(csv.DictReader((META / "fsd50k_dev.csv").open(encoding="utf-8")))
    info = json.loads((META / "fsd50k_dev_info.json").read_text(encoding="utf-8"))
    choices = {name: [] for name in ("cow", "agricultural_machinery",
                                     "dog_bark", "bird_sound", "human_voice")}
    for row in rows:
        key = row["fname"]
        labels = set(row["labels"].split(","))
        title = info[key]["title"]
        target_matches = sum((
            {"Bark", "Dog"} <= labels,
            "Bird_vocalization_and_bird_call_and_bird_song" in labels,
            {"Speech", "Human_voice"} <= labels,
        ))
        if target_matches > 1:
            continue
        if key in AGRICULTURAL_IDS:
            category = "agricultural_machinery"
        elif ("Livestock_and_farm_animals_and_working_animals" in labels
              and COW_WORDS.search(title) and not COW_REJECT.search(title)):
            category = "cow"
        elif "Bark" in labels and "Dog" in labels:
            category = "dog_bark"
        elif "Bird_vocalization_and_bird_call_and_bird_song" in labels:
            category = "bird_sound"
        elif "Speech" in labels and "Human_voice" in labels:
            category = "human_voice"
        else:
            continue
        if category != "cow" and len(choices[category]) >= 200:
            continue
        choices[category].append({
            "category": category, "file": f"fsd50k_{key}.wav", "dataset": "FSD50K",
            "source_id": key, "source_url": f"https://freesound.org/s/{key}/",
            "download_url": f"{FSD_BASE}/{key}.wav", "title": title,
            "original_labels": row["labels"], "uploader": info[key]["uploader"],
            "license": info[key]["license"], "verification": "metadata checked; listening pending",
        })

    esc_rows = csv.DictReader((META / "esc50_metadata.csv").open(encoding="utf-8"))
    fsd_ids = {item["source_id"] for items in choices.values() for item in items}
    esc_ids = set()
    for row in esc_rows:
        if (row["category"] != "cow" or row["src_file"] in fsd_ids
                or row["src_file"] in esc_ids):
            continue
        esc_ids.add(row["src_file"])
        file = row["filename"]
        choices["cow"].append({
            "category": "cow", "file": f"esc50_{file}", "dataset": "ESC-50",
            "source_id": row["src_file"],
            "source_url": f"https://freesound.org/s/{row['src_file']}/",
            "download_url": f"{ESC_BASE}/{file}", "title": "Cow",
            "original_labels": "cow", "uploader": "",
            "license": ("https://creativecommons.org/licenses/by/3.0/"
                        if row["esc10"].lower() == "true"
                        else "https://creativecommons.org/licenses/by-nc/3.0/"),
            "verification": "ESC-50 label checked; listening pending",
        })
    return [item for group in choices.values() for item in group]


def fetch(item):
    path = DATA / item["category"] / item["file"]
    if not path.exists():
        request = urllib.request.Request(item["download_url"], headers={"User-Agent": "SmartAgricultureAudio/1.0"})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                payload = response.read()
        except (urllib.error.URLError, TimeoutError) as error:
            return item, f"download failed: {error}"
        path.write_bytes(payload)
    try:
        audio = sf.info(str(path))
        if audio.frames == 0 or audio.duration < 0.25:
            return item, "empty or too short"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
    except Exception as error:
        return item, f"audio unreadable: {error}"
    return item | {
        "sha256": digest, "duration_seconds": round(audio.duration, 3),
        "sample_rate": audio.samplerate, "channels": audio.channels,
        "bytes": path.stat().st_size,
    }, None


def main():
    provenance = META / "provenance.csv"
    if provenance.exists():
        with provenance.open(newline="", encoding="utf-8") as stream:
            if any(row["dataset"] in {"CowRumIA", "MowIT"} for row in csv.DictReader(stream)):
                raise RuntimeError("Zenodo recordings are present; rerunning this bootstrap script would overwrite provenance.csv.")
    selections = select()
    selected_paths = {DATA / item["category"] / item["file"] for item in selections}
    for category in DATA.iterdir():
        for path in category.iterdir():
            if (path.name.startswith(("fsd50k_", "esc50_"))
                    and path not in selected_paths):
                path.unlink()
    print("Selected:", dict(Counter(item["category"] for item in selections)), flush=True)
    accepted, issues, hashes = [], [], set()
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(fetch, item) for item in selections]
        for index, future in enumerate(as_completed(futures), 1):
            item, error = future.result()
            if error:
                issues.append((item["file"], error))
                (DATA / item["category"] / item["file"]).unlink(missing_ok=True)
            elif item["sha256"] in hashes:
                issues.append((item["file"], "exact duplicate audio"))
                (DATA / item["category"] / item["file"]).unlink(missing_ok=True)
            else:
                hashes.add(item["sha256"])
                accepted.append({key: item.get(key, "") for key in FIELDS})
            if index % 100 == 0:
                print(f"Checked {index}/{len(futures)}", flush=True)
    accepted.sort(key=lambda row: (row["category"], row["file"]))
    with (META / "provenance.csv").open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(accepted)
    (META / "issues.json").write_text(json.dumps(issues, indent=2), encoding="utf-8")
    print("Accepted:", dict(Counter(item["category"] for item in accepted)), flush=True)
    print("Issues:", len(issues), flush=True)


if __name__ == "__main__":
    main()
