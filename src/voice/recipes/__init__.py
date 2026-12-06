"""Experiment recipe registry and built-in scientific recipes."""

from voice.recipes import (
    agent_cascade,
    apcg_calibration,
    gmu_reanalysis,
    pilot_fidelity,
)
from voice.recipes.runner import (
    RecipeContext,
    list_recipes,
    register_recipe,
    run_recipe,
)

__all__ = [
    "RecipeContext",
    "agent_cascade",
    "apcg_calibration",
    "gmu_reanalysis",
    "list_recipes",
    "pilot_fidelity",
    "register_recipe",
    "run_recipe",
]
