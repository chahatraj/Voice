"""Typed configuration loader with inheritance, validation, and deterministic hashing."""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ModelConfig:
    """Runtime settings for local speech model execution."""

    name: str
    backend: str  # 'mock', 'whisper', 'parakeet', 'canary', 'qwen3_asr', 'f5_tts', 'qwen3_tts', 'indic_f5'
    repo_id: str = ""
    dtype: str = "bfloat16"
    batch_size: int = 16
    use_compile: bool = False
    use_triton_kernels: bool = True
    device: str = "auto"
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class FidelityGateConfig:
    """Preregistered thresholds for the Human-Paired Accent Fidelity Gate."""

    gamma_min: float = 0.85
    gamma_max: float = 1.15
    min_l1_spearman_rho: float = 0.75
    max_native_wer_increase_pp: float = 2.0
    min_timbre_similarity: float = 0.70


@dataclass(frozen=True)
class ExperimentConfig:
    """Resolved, immutable configuration for one recipe execution."""

    recipe: str
    batch_name: str
    seed: int = 42
    sample_rate: int = 16000
    num_workers: int = 4
    bootstrap_resamples: int = 2000
    mock_mode: bool = False
    max_speakers: int | None = None
    l1_filter: tuple[str, ...] = ()
    tts_models: tuple[ModelConfig, ...] = ()
    asr_models: tuple[ModelConfig, ...] = ()
    apcg_alphas: tuple[float, ...] = (0.0,)
    fidelity_gate: FidelityGateConfig = field(default_factory=FidelityGateConfig)
    data_source: str = "gmu_saa"
    input_csv: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def config_hash(self) -> str:
        """Returns a deterministic 12-char SHA-256 hash of the resolved config."""
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _parse_model_list(raw: list[dict[str, Any]] | None) -> tuple[ModelConfig, ...]:
    if not raw:
        return ()
    return tuple(
        ModelConfig(
            name=item["name"],
            backend=item["backend"],
            repo_id=item.get("repo_id", ""),
            dtype=item.get("dtype", "bfloat16"),
            batch_size=int(item.get("batch_size", 16)),
            use_compile=bool(item.get("use_compile", False)),
            use_triton_kernels=bool(item.get("use_triton_kernels", True)),
            device=item.get("device", "auto"),
            extra=dict(item.get("extra", {})),
        )
        for item in raw
    )


def load_config(
    config_path: str | Path,
    overrides: dict[str, Any] | None = None,
) -> ExperimentConfig:
    """Loads a YAML config file, resolving optional `inherits` and CLI overrides.

    Args:
        config_path: Path to a recipe YAML file.
        overrides: Optional flat or nested dictionary of overrides.

    Returns:
        Validated immutable ExperimentConfig.

    Raises:
        ValueError: If required fields are missing or invalid.
    """
    path = Path(config_path).resolve()
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}

    if "inherits" in raw:
        parent_path = (path.parent / raw["inherits"]).resolve()
        with parent_path.open("r", encoding="utf-8") as handle:
            parent_raw = yaml.safe_load(handle) or {}
        raw = _deep_merge(parent_raw, {k: v for k, v in raw.items() if k != "inherits"})

    if overrides:
        raw = _deep_merge(raw, overrides)

    if "recipe" not in raw or "batch_name" not in raw:
        raise ValueError(f"Config {path} must define both 'recipe' and 'batch_name'.")

    gate_raw = raw.get("fidelity_gate", {})
    gate = FidelityGateConfig(
        gamma_min=float(gate_raw.get("gamma_min", 0.85)),
        gamma_max=float(gate_raw.get("gamma_max", 1.15)),
        min_l1_spearman_rho=float(gate_raw.get("min_l1_spearman_rho", 0.75)),
        max_native_wer_increase_pp=float(
            gate_raw.get("max_native_wer_increase_pp", 2.0)
        ),
        min_timbre_similarity=float(gate_raw.get("min_timbre_similarity", 0.70)),
    )

    if gate.gamma_min >= gate.gamma_max:
        raise ValueError(
            f"Invalid fidelity gate: gamma_min ({gate.gamma_min}) >= gamma_max ({gate.gamma_max})."
        )

    return ExperimentConfig(
        recipe=str(raw["recipe"]),
        batch_name=str(raw["batch_name"]),
        seed=int(raw.get("seed", 42)),
        sample_rate=int(raw.get("sample_rate", 16000)),
        num_workers=int(raw.get("num_workers", 4)),
        bootstrap_resamples=int(raw.get("bootstrap_resamples", 2000)),
        mock_mode=bool(raw.get("mock_mode", False)),
        max_speakers=(
            int(raw["max_speakers"]) if raw.get("max_speakers") is not None else None
        ),
        l1_filter=tuple(raw.get("l1_filter", ())),
        tts_models=_parse_model_list(raw.get("tts_models")),
        asr_models=_parse_model_list(raw.get("asr_models")),
        apcg_alphas=tuple(float(a) for a in raw.get("apcg_alphas", (0.0,))),
        fidelity_gate=gate,
        data_source=str(raw.get("data_source", "gmu_saa")),
        input_csv=raw.get("input_csv"),
        extra=dict(raw.get("extra", {})),
    )


def save_resolved_config(config: ExperimentConfig, output_path: Path) -> None:
    """Persists the exact resolved configuration alongside run artifacts."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config.to_dict(), handle, sort_keys=False)
