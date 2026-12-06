"""End-to-end offline tests for recipe runner, config inheritance, and repo hygiene."""

from __future__ import annotations

import json
import re
from pathlib import Path

from voice.config import load_config
from voice.paths import ProjectPaths, discover_repo_root
from voice.recipes import list_recipes, run_recipe


def _temp_paths(tmp_path: Path) -> ProjectPaths:
    return ProjectPaths(
        repo_root=discover_repo_root(),
        data_dir=tmp_path / "data",
        artifacts_dir=tmp_path / "artifacts",
        experiments_dir=tmp_path / "experiments",
        cache_root=tmp_path / "cache",
        hf_home=tmp_path / "cache/hf",
        triton_cache_dir=tmp_path / "cache/triton",
        tmp_dir=tmp_path / "cache/tmp",
    )


def test_no_versioned_source_files_in_src() -> None:
    src_root = discover_repo_root() / "src"
    bad = [p.name for p in src_root.rglob("*.py") if re.search(r"_v\d+\.py$", p.name)]
    assert bad == [], f"Found version-numbered source copies (use git instead): {bad}"


def test_config_inheritance_and_hash_determinism() -> None:
    root = discover_repo_root()
    c1 = load_config(
        root / "configs/recipe_pilot_fidelity.yaml", overrides={"mock_mode": True}
    )
    c2 = load_config(
        root / "configs/recipe_pilot_fidelity.yaml", overrides={"mock_mode": True}
    )
    c3 = load_config(
        root / "configs/recipe_pilot_fidelity.yaml",
        overrides={"mock_mode": True, "seed": 99},
    )
    assert c1.config_hash() == c2.config_hash()
    assert c1.config_hash() != c3.config_hash()
    assert set(list_recipes()) >= {
        "gmu_l1_reanalysis",
        "pilot_fidelity",
        "apcg_calibration",
        "agent_cascade",
    }


def test_end_to_end_mock_recipes_write_atomic_artifacts(tmp_path: Path) -> None:
    root = discover_repo_root()
    paths = _temp_paths(tmp_path)

    # 1. Pilot fidelity
    cfg_fid = load_config(
        root / "configs/recipe_pilot_fidelity.yaml",
        overrides={
            "mock_mode": True,
            "extra": {"speakers_per_l1": 2},
            "bootstrap_resamples": 100,
        },
    )
    res_fid = run_recipe(cfg_fid, paths=paths, record_in_log=True)
    assert "headline_metrics" in res_fid
    assert res_fid["headline_metrics"]["primary_gamma"] < 0.85  # Laundering at alpha=0

    # 2. APCG calibration
    cfg_cal = load_config(
        root / "configs/recipe_apcg_calibration.yaml",
        overrides={
            "mock_mode": True,
            "extra": {"speakers_per_l1": 2},
            "bootstrap_resamples": 100,
        },
    )
    res_cal = run_recipe(cfg_cal, paths=paths, record_in_log=True)
    assert res_cal["calibration_passed_all_gates"] is True
    assert abs(res_cal["headline_metrics"]["calibrated_gamma"] - 1.0) < 0.25

    # 3. Agent cascade
    cfg_ag = load_config(
        root / "configs/recipe_agent_cascade.yaml",
        overrides={
            "mock_mode": True,
            "extra": {"speakers_per_l1": 2},
            "bootstrap_resamples": 100,
        },
    )
    res_ag = run_recipe(cfg_ag, paths=paths, record_in_log=True)
    assert res_ag["total_trials"] == 20 * 24  # 10 L1s x 2 speakers x 24 tasks
    assert res_ag["headline_metrics"]["stress_mean_ear"] > 1.0
    cats = res_ag["by_stress_category"]
    ctrl_fail = cats["control"]["delta_task_fail_pp"]
    stress_fail = (
        sum(v["delta_task_fail_pp"] for k, v in cats.items() if k != "control") / 3.0
    )
    assert stress_fail > ctrl_fail

    # Check Marin runs.jsonl logged all 3 runs cleanly.
    runs_lines = (
        (paths.experiments_dir / "runs.jsonl").read_text(encoding="utf-8").splitlines()
    )
    assert len(runs_lines) == 3
    parsed = [json.loads(line) for line in runs_lines]
    assert [r["recipe"] for r in parsed] == [
        "pilot_fidelity",
        "apcg_calibration",
        "agent_cascade",
    ]
