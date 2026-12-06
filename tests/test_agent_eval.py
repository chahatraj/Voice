"""Tests for the 32-task multi-domain counterfactual voice-agent evaluator."""

from __future__ import annotations

from voice.analysis import evaluate_agent_transcript
from voice.data import build_agent_task_suite


def test_all_32_tasks_succeed_on_clean_reference_transcripts() -> None:
    tasks = build_agent_task_suite()
    assert len(tasks) == 32
    assert {t.domain for t in tasks} == {"clinical", "legal", "finance", "daily"}
    assert {t.stress_category for t in tasks} == {
        "control",
        "coda_cluster",
        "dental_fricative",
        "minimal_pair",
    }

    for task in tasks:
        outcome = evaluate_agent_transcript(
            task=task,
            transcript=task.spoken_prompt,
            speaker_id="english_1",
            l1_language="English",
            is_native=True,
            asr_model="oracle",
        )
        assert (
            outcome.task_success
        ), f"Clean prompt failed parser for {task.task_id}: {outcome}"
        assert outcome.wer == 0.0
        assert outcome.failure_mode == "none"


def test_single_phoneme_corruption_breaks_clinical_and_legal_slots() -> None:
    tasks = {t.task_id: t for t in build_agent_task_suite()}

    # Clinical minimal pair: sixteen -> sixty mg
    out1 = evaluate_agent_transcript(
        task=tasks["clin_mp_dose_sixteen"],
        transcript="Prescribe sixty milligrams for daily blood pressure",
        speaker_id="khmer_1",
        l1_language="Khmer",
        is_native=False,
        asr_model="test_asr",
    )
    assert not out1.task_success
    assert out1.tool_name_exact is True
    assert out1.failure_mode == "slot_corrupted"
    assert "sixteen" in out1.corrupted_critical_tokens

    # Legal coda cluster: drafts/logs -> draft/log
    out2 = evaluate_agent_transcript(
        task=tasks["legal_coda_drafts"],
        transcript="Seal sick witness draft and export court log",
        speaker_id="thai_1",
        l1_language="Thai",
        is_native=False,
        asr_model="test_asr",
    )
    assert not out2.task_success
    assert out2.failure_mode == "slot_corrupted"
    assert set(out2.corrupted_critical_tokens) >= {"six", "drafts", "logs"}
