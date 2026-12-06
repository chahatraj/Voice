"""Matplotlib font setup enforcing Amazon Ember (with Display Light titles) or Cantarell.

Licensed Amazon Ember files live in scratch (`$PLOT_FONT_DIR`) and are never committed.
"""

from __future__ import annotations

import glob
import os
from pathlib import Path

FAMILIES = {"ember": "Amazon Ember", "cantarell": "Cantarell"}
FONT_GLOBS = ("*.otf", "*.ttf", "*.ttc")
SYSTEM_DIRS = ("/usr/share/fonts", "/usr/local/share/fonts")


def _register_dir(font_manager, folder: str) -> None:
    for pattern in FONT_GLOBS:
        for path in glob.glob(os.path.join(folder, "**", pattern), recursive=True):
            font_manager.fontManager.addfont(path)


def _available(font_manager, family: str) -> bool:
    try:
        font_manager.findfont(family, fallback_to_default=False)
    except ValueError:
        return False
    return True


def setup(size: float = 11.5) -> tuple[str, str]:
    """Registers Amazon Ember / Cantarell and updates Matplotlib rcParams.

    Returns:
        Tuple of ``(body_family, title_family)``. When Amazon Ember Display is
        installed, ``title_family`` is ``'Amazon Ember Display'`` (matching
        ``sauce_architecture.pdf``).
    """
    import matplotlib
    from matplotlib import font_manager

    extra_dirs = [
        os.environ.get("PLOT_FONT_DIR", ""),
        os.environ.get("DECK_FONT_DIR", ""),
        (
            str(Path(os.environ.get("SCRATCH_CACHE", "")) / "fonts/amazon_ember")
            if os.environ.get("SCRATCH_CACHE")
            else ""
        ),
        "/projects/antonis/darpa-synth-shared/fonts/amazon_ember",
        *SYSTEM_DIRS,
    ]
    for folder in extra_dirs:
        if folder and os.path.isdir(folder):
            _register_dir(font_manager, folder)

    forced = os.environ.get("PLOT_FONT", "").lower()
    order = (
        [FAMILIES[forced]]
        if forced in FAMILIES
        else [FAMILIES["ember"], FAMILIES["cantarell"]]
    )
    for family in order:
        if _available(font_manager, family):
            title_family = (
                "Amazon Ember Display"
                if family == "Amazon Ember"
                and _available(font_manager, "Amazon Ember Display")
                else family
            )
            matplotlib.rcParams.update(
                {
                    "font.family": "sans-serif",
                    "font.sans-serif": [family],
                    "font.size": size,
                    "axes.edgecolor": "#4b5563",
                    "axes.linewidth": 0.9,
                    "axes.spines.top": False,
                    "axes.spines.right": False,
                    "axes.grid": False,
                    "figure.facecolor": "white",
                    "axes.facecolor": "white",
                    "pdf.fonttype": 42,
                    "ps.fonttype": 42,
                    "svg.fonttype": "none",
                }
            )
            return family, title_family

    raise RuntimeError(
        "Neither Amazon Ember nor Cantarell was found. Set PLOT_FONT_DIR to Amazon Ember "
        "or install Cantarell (abattis-cantarell-fonts)."
    )
