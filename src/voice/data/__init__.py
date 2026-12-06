"""Data loaders, L1 phonological taxonomy, and counterfactual agent task suites."""

from voice.data.corpora import (
    PrefetchAudioBatcher,
    STELLA_PASSAGE,
    STELLA_REF_TEXT,
    STELLA_TARGET_TEXT,
    build_synthetic_fixture_speakers,
    load_audio_mono,
    load_gmu_csv_records,
    load_local_audio_directory,
    split_reference_and_target,
)
from voice.data.tasks import build_agent_task_suite
from voice.data.taxonomy import L1_TAXONOMY, LanguageProfile, canonicalize_l1

__all__ = [
    "L1_TAXONOMY",
    "LanguageProfile",
    "PrefetchAudioBatcher",
    "STELLA_PASSAGE",
    "STELLA_REF_TEXT",
    "STELLA_TARGET_TEXT",
    "build_agent_task_suite",
    "build_synthetic_fixture_speakers",
    "canonicalize_l1",
    "load_audio_mono",
    "load_gmu_csv_records",
    "load_local_audio_directory",
    "split_reference_and_target",
]
