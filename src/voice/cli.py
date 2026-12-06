"""Command-line entry point for Voice recipes (`voice-run` / `python -m voice.cli`)."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from typing import Any

from voice.config import load_config
from voice.recipes import list_recipes, run_recipe


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="voice-run",
        description="Run a Voice accent-synthesis / ASR / voice-agent experiment recipe.",
    )
    parser.add_argument(
        "--config",
        type=str,
        help="Path to a YAML recipe config (e.g. configs/recipe_pilot_fidelity.yaml).",
    )
    parser.add_argument(
        "--list-recipes",
        action="store_true",
        help="List all registered recipe names and exit.",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run with deterministic mock TTS/ASR backends (for CI/smoke tests only).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed override.",
    )
    parser.add_argument(
        "--max-speakers",
        type=int,
        default=None,
        help="Optional cap on number of speakers (for fast pilots).",
    )
    parser.add_argument(
        "--input-csv",
        type=str,
        default=None,
        help="Optional input CSV path override (used by gmu_l1_reanalysis).",
    )
    parser.add_argument(
        "--batch-name",
        type=str,
        default=None,
        help="Optional batch folder suffix override.",
    )
    parser.add_argument(
        "--no-log",
        action="store_true",
        help="Do not append this run to experiments/runs.jsonl.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    if args.list_recipes:
        for name in list_recipes():
            print(name)
        return

    if not args.config:
        print(
            "Error: --config is required unless --list-recipes is passed.",
            file=sys.stderr,
        )
        sys.exit(2)

    overrides: dict[str, Any] = {}
    if args.mock:
        overrides["mock_mode"] = True
    if args.seed is not None:
        overrides["seed"] = args.seed
    if args.max_speakers is not None:
        overrides["max_speakers"] = args.max_speakers
    if args.input_csv is not None:
        overrides["input_csv"] = args.input_csv
    if args.batch_name is not None:
        overrides["batch_name"] = args.batch_name

    config = load_config(args.config, overrides=overrides)
    summary = run_recipe(config, record_in_log=not args.no_log)
    print(json.dumps(summary.get("headline_metrics", summary), indent=2))


if __name__ == "__main__":
    main()
