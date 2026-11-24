# Dataset preparation report

## Prepared recordings

| Category | FSD50K | ESC-50 | CowRumIA | MowIT | Freesound | Total | Target |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cow | 26 | 20 | 154 | 0 | 0 | **200** | about 200 |
| agricultural_machinery | 4 | 0 | 0 | 31 | 140 | **175** | 200 |
| dog_bark | 200 | 0 | 0 | 0 | 0 | 200 | about 200 |
| bird_sound | 200 | 0 | 0 | 0 | 0 | 200 | about 200 |
| human_voice | 200 | 0 | 0 | 0 | 0 | 200 | about 200 |
| **Total** | **630** | **20** | **154** | **31** | **140** | **975** | **about 1,000** |

The five class folders under `data/` hold WAV files. Total audio size is **817,421,476 bytes (779.6 MiB)**. Every provenance entry points to an existing file. All 140 new Freesound WAV files decoded, passed level checks, and match their stored SHA-256 values. All 975 SHA-256 values are distinct. Exact duplicates and repeat Freesound source IDs were excluded. This does not prove that acoustically similar clips or different excerpts from the same underlying recording are absent.

The local `metadata/provenance.csv` records each file's original source ID, source URL, licence, checksum, audio properties, and verification status. Freesound additions are grouped by uploader. The seed-42 split used **696 training, 147 validation, and 132 test recordings**, with zero shared recorded source groups across splits. The recorded run achieved **86.4% test accuracy**. See [the evaluation metrics](results/training_info.json).

## Sources and selection

- **FSD50K:** The original 630 clips remain. The individually addressable [FSD50K mirror](https://huggingface.co/datasets/Fhrozen/FSD50k) supplied development labels and per-file metadata. The four existing machinery clips had tractor-specific titles; generic engines and vehicles were excluded.
- **ESC-50:** The original 20 cow excerpts remain, with one excerpt retained per original Freesound recording. Source: [ESC-50](https://github.com/karolpiczak/ESC-50).
- **CowRumIA:** Added 154 expert-labelled cow vocalization clips from the [CowRumIA dataset](https://zenodo.org/records/20406266): 100 `Posta` and 54 `Venaderos` farm-session files. The archive also includes externally sourced recordings; those were excluded because their individual origins and licences need separate confirmation. Clips shorter than 0.25 seconds, longer than five seconds, silent, or unreadable were excluded. Its archive MD5 was verified against Zenodo. Farm site is the conservative source group.
- **MowIT:** Added 31 recordings of the documented grass-cutting agricultural robot from the [MowIT sound dataset](https://zenodo.org/records/7194547). The archive has paired microphones for 31 events; only its `audio_` recording was retained for each event. Collection/acquisition folder is the source group. The archive MD5 was verified against Zenodo.
- **Freesound:** Added 140 individually identified recordings using the Freesound API and its high-quality Ogg previews, decoded to 16 kHz mono PCM WAV. Titles, descriptions, and tags explicitly support tractors, combine harvesters, a rotavator, threshers, hay equipment, or an orchard mower. Generic road vehicles, construction machinery, synthetic effects, ambiguous ambience, and known repeat sources were excluded. Search metadata is saved in `metadata/freesound_machinery_candidates.json`; each accepted original ID, uploader, licence, and source URL is in `metadata/provenance.csv`.

The Zenodo records identify **CC BY 4.0** for CowRumIA and MowIT, covering the added selected recordings according to their published terms. The CowRumIA archive README also states CC BY 4.0. Of the 140 Freesound additions, **69 are CC0, 61 are CC BY, and 10 are CC BY-NC**. The ten noncommercial tractor recordings were individually checked and included only after the preferred-licence pool ran short. Preserve attribution and noncommercial restrictions as applicable. Existing FSD50K and ESC-50 clips retain their individual provenance licences, including CC BY-NC and CC Sampling Plus; see `metadata/provenance.csv` before redistributing audio.

## Blockers and review needed

Agricultural machinery is **25 recordings short** of 200. Targeted Freesound searches covered tractors, combine harvesters, agricultural pumps, power tillers, threshers, and related farm equipment. Agricultural pump results lacked clear qualifying recordings, while many other search hits were generic vehicles, construction equipment, synthetic effects, mixed ambience, repeated takes, or unsuitable licences. No such audio was relabelled to fill the gap. The MowIT archive yields 31 distinct events after paired-microphone deduplication.

**Manual listening review remains pending** for the added clips and for the original dataset. Dataset labels and source descriptions support the categories, but metadata and decoding alone cannot establish every clip's audible content. Some clips exceed five seconds; the unchanged loader uses its loudest five-second window, which may select a different sound in a mixed recording. Freesound previews are lossy versions of the source recordings despite the WAV conversion. The group split prevents known source groups from crossing splits, but CowRumIA's site-level grouping gives only two large farm groups and therefore an uneven cow split (154/30/16 in the checked seed-42 split). Do not treat an eventual score as a farm-independent evaluation without further session/site metadata and review.

## Training with local audio

The audio collection, raw source metadata, and local split manifest are kept outside version control. For the folder layout, provenance format, and training command, see [the README](README.md#training).
