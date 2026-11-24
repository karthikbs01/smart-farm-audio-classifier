"""Collect documented farm-machine Freesound previews; no model training."""
import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import time
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "metadata"
PROVENANCE = META / "provenance.csv"
CANDIDATES = META / "freesound_machinery_candidates.json"
QUERIES = [
    "tractor", "tractor engine", "farm tractor", "combine harvester",
    "harvester machine", "agricultural irrigation pump", "irrigation pump",
    "power tiller", "rotary tiller", "thresher", "farm machinery",
    "tracteur", "traktori", "traktor", "tractor ploughing",
    "combine", "cultivator machine", "farm diesel engine",
    "motorized tiller", "rotavator", "agricultural machinery",
    "farm plough", "plowing tractor", "farm harvester", "rice harvester",
    "grain harvester", "farm baler", "hay baler", "forage harvester",
    "farm mower", "agricultural machine", "farm irrigation engine",
]
EXTRA_QUERIES = [
    "Zetor", "John Deere", "Massey Ferguson", "Kubota tractor",
    "New Holland tractor", "farm equipment", "hay baler", "bale wrapper",
    "harvesting tractor", "harvester", "irrigation diesel pump",
    "tractor motor", "cultivator", "agricultural mower",
]
FIELDS = "id,name,description,tags,license,duration,previews,username,url,type"
CC0 = "creativecommons.org/publicdomain/zero/1.0/"
CCBY = "creativecommons.org/licenses/by/"
NC_VERIFIED_IDS = {781077, 103649, 325680, 474160, 274230, 53474, 475694, 655063, 418240, 863489}
TAG_VERIFIED_IDS = {
    123993: "tractor", 263843: "tractor", 696674: "tractor",
    17578: "tractor", 67832: "tractor", 60133: "tractor",
    406808: "tractor", 718407: "tractor", 421054: "power_tiller",
    157885: "tractor", 157839: "tractor", 571590: "farm_mower",
    584727: "hay_baler", 584779: "hay_baler", 440508: "tractor",
    340716: "tractor", 340715: "tractor", 340704: "tractor",
    340703: "tractor", 340702: "tractor", 340701: "tractor",
    340699: "tractor", 340722: "tractor", 340700: "tractor",
    250315: "combine_harvester", 577582: "hay_baler",
    **{source_id: "tractor" for source_id in NC_VERIFIED_IDS},
}
REJECT_IDS = {
    256807, 256809, 272198, 367845, 377233, 429788, 453983,
    469851, 486508, 539757, 659253, 728778, 819626,
    78897, 78898, 98579, 269070, 335225, 394822, 507849,
    570376, 622341, 630568, 633142, 636728, 660877, 685037,
    700300, 719386, 77308, 194972, 256807, 256809,
}


def request_json(url, token):
    request = urllib.request.Request(url, headers={
        "Authorization": "Token " + token, "User-Agent": "SmartAgricultureAudio/1.0"
    })
    with urllib.request.urlopen(request, timeout=45) as response:
        return json.load(response)


def discover(token, queries):
    results = {item["id"]: item for item in json.loads(CANDIDATES.read_text(encoding="utf-8"))} if CANDIDATES.exists() else {}
    counts = {}
    for query in queries:
        page = 1
        found = 0
        while page <= 5:
            url = "https://freesound.org/apiv2/search/text/?" + urllib.parse.urlencode({
                "query": query, "page": page, "page_size": 150, "fields": FIELDS,
            })
            data = request_json(url, token)
            for item in data["results"]:
                results[item["id"]] = item
                found += 1
            if not data.get("next"):
                break
            page += 1
            time.sleep(0.15)
        counts[query] = (data["count"], found)
    CANDIDATES.write_text(json.dumps(list(results.values()), ensure_ascii=False, indent=2), encoding="utf-8")
    print("Search results (available, inspected):", counts)
    print("Unique metadata records:", len(results))


def classify(item):
    if item["id"] in REJECT_IDS:
        return None
    if item["id"] in TAG_VERIFIED_IDS:
        return TAG_VERIFIED_IDS[item["id"]]
    name = re.sub(r"[_-]", " ", item.get("name", "").lower())
    desc = re.sub(r"<[^>]+>", " ", item.get("description") or "").lower()
    tags = " ".join(item.get("tags") or []).lower()
    text = name + " " + desc + " " + tags
    if re.search(r"tractor\s*beam|tractor\s*pull|tractor\s*tyre|toy\s*tractor|model\s*tractor|video\s*game|synth|simulation|sci.?fi", name):
        return None
    if re.search(r"construction|landfill|back\s*hoe|excavator|terminal\s*tractor|tractor\s*truck|snow|lawn|garden|race|parade|festiv|demonstrat|footstep|bird|cricket|countryside|village\s*square|ambien|background|horn|beep|seat|door|hand.?rail|click|chain|ping|lever|steering|cobblestone|truck|vehicle\s*passing|pneumo|steam\s*tractor|tractor\s*demo", name):
        return None
    if re.search(r"\b(combine\s+harvester|harvesting\s+machine|combine\s+machine)\b", name):
        return "combine_harvester"
    if re.search(r"\b(power\s+tiller|rotary\s+tiller|farm\s+tiller|agricultural\s+tiller|rotavator)\b", name):
        return "power_tiller"
    if re.search(r"\b(thresher|threshing\s+machine)\b", name):
        return "thresher"
    if re.search(r"\b(irrigation\s+pump|farm\s+pump|agricultural\s+pump|water\s+pump\s+on\s+farm)\b", name):
        return "irrigation_pump"
    if re.search(r"\b(tractor|tracteur|traktor|traktori|traktori|traktori)\b", name) and re.search(r"\b(engine|start|idle|drive|driving|field|farm|working|running|motor|pass|movement|accelerat|diesel|plough|plow|mow|harrow|tractor|tracteur|traktor|traktori)\b", text):
        return "tractor"
    return None


def shortlist(items, existing_ids):
    accepted = []
    for item in items:
        licence = (item.get("license") or "").lower()
        if CC0 not in licence and CCBY not in licence and item["id"] not in NC_VERIFIED_IDS:
            continue
        if ("by-nc" in licence and item["id"] not in NC_VERIFIED_IDS) or "by-sa" in licence or "nd" in licence:
            continue
        if item["id"] in existing_ids or not 2 <= item.get("duration", 0) <= 300:
            continue
        if not (item.get("previews") or {}).get("preview-hq-ogg"):
            continue
        machine = classify(item)
        if machine:
            accepted.append((machine, item))
    accepted.sort(key=lambda pair: (
        0 if CC0 in (pair[1].get("license") or "") else 1 if CCBY in (pair[1].get("license") or "") else 2,
        {"combine_harvester": 0, "power_tiller": 1, "thresher": 2, "irrigation_pump": 3, "hay_baler": 4, "farm_mower": 5, "tractor": 6}[pair[0]],
        pair[1]["id"],
    ))
    return accepted


def convert_preview(payload):
    result = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", "pipe:0",
         "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", "-f", "wav", "pipe:1"],
        input=payload, capture_output=True, check=True,
    )
    return result.stdout


def fetch_candidate(machine, item):
    import io
    url = item["previews"]["preview-hq-ogg"]
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "SmartAgricultureAudio/1.0"}), timeout=90) as response:
        wav = convert_preview(response.read())
    audio, rate = sf.read(io.BytesIO(wav), dtype="float32")
    if float(np.sqrt(np.mean(np.square(audio, dtype=np.float64)))) < 0.002:
        raise ValueError("Low signal level")
    sha = hashlib.sha256(wav).hexdigest()
    filename = f"freesound_{item['id']}.wav"
    row = {
        "category": "agricultural_machinery", "file": filename,
        "dataset": "Freesound", "source_id": str(item["id"]),
        "source_group": "Freesound:uploader:" + (item.get("username") or "unknown"),
        "source_url": item.get("url") or f"https://freesound.org/s/{item['id']}/",
        "title": item["name"], "original_labels": machine + "; " + ", ".join(item.get("tags") or []),
        "uploader": item.get("username") or "", "license": item["license"],
        "sha256": sha, "duration_seconds": round(len(audio) / rate, 3),
        "sample_rate": rate, "channels": 1, "bytes": len(wav),
        "verification": "Farm-machine title/tags checked; high-quality preview; listening pending",
    }
    return row, wav


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["discover", "discover-extra", "inspect", "collect"])
    args = parser.parse_args()
    token = os.environ["FREESOUND_API_KEY"]
    if args.phase in {"discover", "discover-extra"}:
        discover(token, QUERIES if args.phase == "discover" else EXTRA_QUERIES)
        return
    items = json.loads(CANDIDATES.read_text(encoding="utf-8"))
    with PROVENANCE.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    existing_ids = {int(row["source_id"]) for row in rows if row["dataset"] in {"Freesound", "FSD50K"} and row["source_id"].isdigit()}
    choices = shortlist(items, existing_ids)
    print("Shortlist:", dict(Counter(machine for machine, _ in choices)))
    if args.phase == "inspect":
        for machine, item in choices[:230]:
            print(item["id"], machine, round(item["duration"], 1), item["license"], repr(item["name"]), item.get("username"))
        return
    needed = 200 - sum(row["category"] == "agricultural_machinery" for row in rows)
    hashes = {row["sha256"] for row in rows}
    fields = list(rows[0])
    added = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(fetch_candidate, machine, item): item["id"] for machine, item in choices}
        for future in as_completed(futures):
            if len(added) >= needed:
                continue
            try:
                row, wav = future.result()
                if row["sha256"] in hashes:
                    continue
                (ROOT / "data" / "agricultural_machinery" / row["file"]).write_bytes(wav)
                added.append(row)
                hashes.add(row["sha256"])
                if len(added) % 20 == 0:
                    print("Added", len(added), "of", needed, flush=True)
            except Exception as error:
                print("Skipped", futures[future], type(error).__name__, flush=True)
    rows.extend(added)
    rows.sort(key=lambda row: (row["category"], row["dataset"], row["file"]))
    with PROVENANCE.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print("Added", len(added), "machinery recordings; total", 200 - needed + len(added))


if __name__ == "__main__":
    main()
