"""Canonical path resolution for the Voice library.

All paths derive from environment variables or repository discovery so no user-specific
or cluster-specific directories are hard-coded inside library code.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProjectPaths:
    """Resolved canonical paths for code, data, caches, and experiment logs."""

    repo_root: Path
    data_dir: Path
    artifacts_dir: Path
    experiments_dir: Path
    cache_root: Path
    hf_home: Path
    triton_cache_dir: Path
    tmp_dir: Path

    def ensure_dirs(self) -> None:
        """Creates mutable output and cache directories if missing."""
        for path in (
            self.data_dir,
            self.artifacts_dir,
            self.experiments_dir,
            self.experiments_dir / "batches",
            self.cache_root,
            self.hf_home,
            self.triton_cache_dir,
            self.tmp_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


def discover_repo_root(start: Path | None = None) -> Path:
    """Finds the repository root from VOICE_PROJECT_ROOT or pyproject.toml."""
    env_root = os.environ.get("VOICE_PROJECT_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()

    cursor = (start or Path(__file__)).resolve()
    for parent in (cursor, *cursor.parents):
        if (parent / "pyproject.toml").is_file():
            return parent
    return Path.cwd().resolve()


def resolve_paths(repo_root: Path | None = None) -> ProjectPaths:
    """Resolves canonical project and cache directories from the environment."""
    root = (repo_root or discover_repo_root()).resolve()
    default_cache = Path(
        os.environ.get("SCRATCH_CACHE", str(root / ".cache"))
    ).expanduser()
    hf_home = Path(
        os.environ.get("HF_HOME", str(default_cache / "hf_cache"))
    ).expanduser()
    triton_cache = Path(
        os.environ.get("TRITON_CACHE_DIR", str(default_cache / "triton"))
    ).expanduser()
    tmp_dir = Path(os.environ.get("TMPDIR", str(default_cache / "tmp"))).expanduser()
    data_dir = Path(os.environ.get("VOICE_DATA_DIR", str(root / "data"))).expanduser()
    artifacts_dir = Path(
        os.environ.get("VOICE_ARTIFACTS_DIR", str(root / "artifacts"))
    ).expanduser()

    return ProjectPaths(
        repo_root=root,
        data_dir=data_dir,
        artifacts_dir=artifacts_dir,
        experiments_dir=root / "experiments",
        cache_root=default_cache,
        hf_home=hf_home,
        triton_cache_dir=triton_cache,
        tmp_dir=tmp_dir,
    )
