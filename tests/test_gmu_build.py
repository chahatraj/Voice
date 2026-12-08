"""Paired GMU dataset build: speaker list, OSF index, split-point finder, manifest loader."""

import csv

from voice.data import load_local_audio_directory
from voice.data.gmu_build import (
    PASSAGE_WORDS,
    REF_LAST_INDEX,
    find_split_time,
    load_osf_index,
    load_speaker_list,
)


def _words(text):
    return [(w, i * 0.5, i * 0.5 + 0.4) for i, w in enumerate(text.split())]


START = "please call stella ask her to bring these things with her from the"


def test_resources_cover_the_331_speakers():
    speakers = load_speaker_list()
    assert len(speakers) == 331
    index = load_osf_index()
    assert "mp3" in index["khmer7"]
    found = sum(1 for s in speakers if s["speaker_id"] in index)
    assert found == 325  # 6 speakers are not on OSF and must be uploaded


def test_split_after_store():
    assert PASSAGE_WORDS[REF_LAST_INDEX] == "store"
    r = find_split_time(_words(START + " store six spoons of fresh"))
    assert r.method == "anchor" and abs(r.split_s - 6.95) < 1e-6


def test_split_when_store_is_misheard():
    r = find_split_time(_words(START + " stove six spoons of fresh"))
    assert r.method == "neighbor" and abs(r.split_s - 6.95) < 1e-6
    r = find_split_time(_words(START + " stor sick spoons of fresh"))
    assert r.method == "neighbor" and abs(r.split_s - 6.95) < 1e-6


def test_split_fails_cleanly():
    assert find_split_time([]).method == "failed"
    assert find_split_time(_words("hello there")).split_s is None


def test_manifest_loader_uses_clips_and_skips_flagged(tmp_path):
    rows = [
        {
            "speaker_id": "khmer7",
            "l1_language": "Khmer",
            "country": "Cambodia",
            "full_audio_path": "audio/full/khmer7.wav",
            "ref_audio_path": "audio/ref/khmer7.wav",
            "target_audio_path": "audio/target/khmer7.wav",
            "qc_flag": "ok",
        },
        {
            "speaker_id": "thai9",
            "l1_language": "Thai",
            "country": "Thailand",
            "full_audio_path": "audio/full/thai9.wav",
            "qc_flag": "no_split",
        },
    ]
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    speakers = load_local_audio_directory(manifest, tmp_path)
    assert [s.speaker_id for s in speakers] == ["khmer7"]
    s = speakers[0]
    assert s.prompt_audio.endswith("audio/ref/khmer7.wav")
    assert s.heldout_audio.endswith("audio/target/khmer7.wav")
