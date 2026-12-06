"""Reproducible recipe runner with atomic artifacts, git stamping, and Marin run logging."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from voice.config import ExperimentConfig, save_resolved_config
from voice.paths import ProjectPaths, resolve_paths

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class RecipeContext:
    """Immutable metadata and filesystem handles passed into every recipe."""

    config: ExperimentConfig
    paths: ProjectPaths
    run_id: str
    batch_dir: Path
    git_commit: str
    git_dirty: bool
    config_hash: str
    started_at_utc: str


RecipeFn = Callable[[RecipeContext], dict[str, Any]]
_RECIPE_REGISTRY: dict[str, RecipeFn] = {}


def register_recipe(name: str) -> Callable[[RecipeFn], RecipeFn]:
    """Registers a named experiment recipe in the global dispatcher."""

    def _decorator(fn: RecipeFn) -> RecipeFn:
        if name in _RECIPE_REGISTRY:
            raise ValueError(f"Duplicate recipe registration: {name!r}")
        _RECIPE_REGISTRY[name] = fn
        return fn

    return _decorator


def list_recipes() -> list[str]:
    """Returns sorted names of all registered recipes."""
    return sorted(_RECIPE_REGISTRY)


def get_git_revision(repo_root: Path) -> tuple[str, bool]:
    """Returns ``(short_sha, is_dirty)`` for the repository, or ``('unknown', True)``."""
    try:
        sha = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--short=10", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "-C", str(repo_root), "status", "--porcelain"],
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
        )
        return sha, dirty
    except Exception:
        return "uncommitted", True


def write_json_atomic(path: Path, payload: Any) -> None:
    """Writes JSON atomically via a PID-unique temp file and ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{os.getpid()}.tmp"
    with tmp_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=False)
        handle.write("\n")
    os.replace(tmp_path, path)


def write_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    """Writes newline-delimited JSON atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{os.getpid()}.tmp"
    with tmp_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=False) + "\n")
    os.replace(tmp_path, path)


def append_run_registry(runs_jsonl: Path, entry: dict[str, Any]) -> None:
    """Appends one machine-readable run summary record to ``experiments/runs.jsonl``."""
    runs_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with runs_jsonl.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, sort_keys=False) + "\n")


def run_recipe(
    config: ExperimentConfig,
    paths: ProjectPaths | None = None,
    record_in_log: bool = True,
) -> dict[str, Any]:
    """Executes a registered recipe, saving resolved config, summary JSON, and run entry.

    Args:
        config: Validated immutable ExperimentConfig.
        paths: Optional ProjectPaths override (defaults to canonical discovery).
        record_in_log: If True, appends a machine-readable row to ``experiments/runs.jsonl``.

    Returns:
        Dictionary of recipe summary metrics and artifact paths.
    """
    if config.recipe not in _RECIPE_REGISTRY:
        raise KeyError(
            f"Unknown recipe {config.recipe!r}. Registered: {list_recipes()}"
        )

    resolved_paths = paths or resolve_paths()
    resolved_paths.ensure_dirs()

    now = datetime.now(timezone.utc)
    date_tag = now.strftime("%Y-%m-%d")
    ts_tag = now.strftime("%Y%m%dT%H%M%SZ")
    cfg_hash = config.config_hash()
    git_sha, git_dirty = get_git_revision(resolved_paths.repo_root)
    run_id = f"{ts_tag}_{config.recipe}_{cfg_hash[:6]}_s{config.seed}"
    batch_dir = (
        resolved_paths.experiments_dir / "batches" / f"{date_tag}-{config.batch_name}"
    )
    batch_dir.mkdir(parents=True, exist_ok=True)

    ctx = RecipeContext(
        config=config,
        paths=resolved_paths,
        run_id=run_id,
        batch_dir=batch_dir,
        git_commit=git_sha,
        git_dirty=git_dirty,
        config_hash=cfg_hash,
        started_at_utc=now.isoformat(),
    )
    save_resolved_config(config, batch_dir / "resolved_config.yaml")

    t0 = time.perf_counter()
    status = "done"
    error_msg: str | None = None
    summary: dict[str, Any] = {}
    try:
        LOGGER.info(
            "Starting recipe=%s run_id=%s mock=%s seed=%d",
            config.recipe,
            run_id,
            config.mock_mode,
            config.seed,
        )
        summary = _RECIPE_REGISTRY[config.recipe](ctx)
    except Exception as exc:
        status = "failed"
        error_msg = f"{type(exc).__name__}: {exc}"
        LOGGER.exception("Recipe %s failed", config.recipe)
        raise
    finally:
        elapsed_s = round(time.perf_counter() - t0, 3)
        run_record = {
            "run_id": run_id,
            "timestamp_utc": ctx.started_at_utc,
            "batch": f"{date_tag}-{config.batch_name}",
            "recipe": config.recipe,
            "config_hash": cfg_hash,
            "git_commit": git_sha,
            "git_dirty": git_dirty,
            "seed": config.seed,
            "mock_mode": config.mock_mode,
            "status": status,
            "elapsed_s": elapsed_s,
            "artifact_dir": (
                str(batch_dir.relative_to(resolved_paths.repo_root))
                if batch_dir.is_relative_to(resolved_paths.repo_root)
                else str(batch_dir)
            ),
            "metrics": summary.get("headline_metrics", {}),
            "error": error_msg,
        }
        write_json_atomic(batch_dir / "run_manifest.json", run_record)
        if record_in_log:
            append_run_registry(
                resolved_paths.experiments_dir / "runs.jsonl", run_record
            )

    write_json_atomic(batch_dir / "summary.json", summary)
    LOGGER.info(
        "Finished recipe=%s run_id=%s in %.2fs", config.recipe, run_id, elapsed_s
    )
    return summary
