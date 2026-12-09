"""Model-free parts of voice.stages: grouping, agent-call normalization, scoring, fidelity."""

import numpy as np
import pandas as pd

from voice import stages
from voice.data import build_agent_task_suite


def test_take_per_group_is_stable():
    df = pd.DataFrame(
        {"speaker_id": [f"s{i}" for i in range(10)], "group": ["a"] * 6 + ["b"] * 4}
    )
    a = stages.take_per_group(df, 2)
    assert a.groupby("group").size().tolist() == [2, 2]
    assert a.equals(stages.take_per_group(df, 2))
    assert len(stages.take_per_group(df, None)) == 10


def test_agent_calls_are_normalized_and_scored():
    tasks = build_agent_task_suite()
    cat = stages.tool_catalog(tasks)
    by_id = {t.task_id: t for t in tasks}
    t = next(t for t in tasks if t.expected_call.tool_name == "prescribe_dose")
    good = stages.normalize_call(
        {
            "tool": "prescribe_dose",
            "arguments": {"dose_mg": "16", "indication": " Blood  Pressure"},
        },
        cat,
    )
    bad = stages.normalize_call(
        {
            "tool": "prescribe_dose",
            "arguments": {"dose_mg": 60, "indication": "blood pressure"},
        },
        cat,
    )
    scored = stages.score_calls(by_id, [t.task_id] * 3, [good, bad, None])
    assert [r["success"] for r in scored] == [True, False, False]
    assert [r["failure"] for r in scored] == ["none", "wrong_argument", "wrong_tool"]


def test_argument_matching_is_lenient_on_wording_strict_on_meaning():
    assert stages.argument_matches("drafts", "witness drafts")
    assert stages.argument_matches("gmail", "gmail.com")
    assert not stages.argument_matches("tasks", "tax")
    assert not stages.argument_matches(16, 60)
    assert stages.argument_matches(16, "16")
    assert stages.argument_matches(True, "true") and not stages.argument_matches(
        True, None
    )


def test_amplification_table():
    df = pd.DataFrame(
        {
            "group": ["Native English"] * 4 + ["Thailand"] * 4,
            "is_native": [True] * 4 + [False] * 4,
            "wer": [0.0] * 4 + [0.1] * 4,
            "success": [True] * 4 + [True, False, False, True],
        }
    )
    t = stages.amplification_table(df)
    row = t.iloc[0]
    assert row.wer_gap_pts == 10.0 and row.failure_gap_pts == 50.0 and row.EAR == 5.0


def _asr_rows(wer_by_group, kind):
    rows = []
    for g, wers in wer_by_group.items():
        for i, w in enumerate(wers):
            rows.append(
                {
                    "speaker_id": f"{g}{i}",
                    "group": g,
                    "is_native": g == "Native English",
                    "asr_model": "whisper",
                    "reference": "a b c",
                    "transcript": "a b c",
                    "wer": w,
                    "accuracy_pct": 100 * (1 - w),
                    "wrong_words": "",
                    **(
                        {"setting": "cfg2", "cfg_strength": 2.0}
                        if kind == "syn"
                        else {}
                    ),
                }
            )
    return pd.DataFrame(rows)


def test_fidelity_report_detects_softened_accents():
    human = _asr_rows(
        {
            "Native English": [0.02, 0.02],
            "Thailand": [0.22, 0.22],
            "Nepal": [0.12, 0.12],
        },
        "hum",
    )
    clone = _asr_rows(
        {
            "Native English": [0.02, 0.02],
            "Thailand": [0.12, 0.12],
            "Nepal": [0.07, 0.07],
        },
        "syn",
    )
    rep, tab = stages.fidelity_report(human, clone)
    assert np.isclose(rep.retention_slope_gamma, 0.5, atol=1e-6)
    assert set(tab.group) == {"Thailand", "Nepal"}
    assert rep.guidance_alpha == 2.0
