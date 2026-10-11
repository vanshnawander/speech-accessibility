"""Resolve local workflow imports without changing the layout inside Modal images.

Local commands may be run directly (``python scripts/evaluation/quick_dev_eval.py``)
or imported as packages. Some workers share helpers from other workflow folders.
Modal images already upload those helpers as flat modules under ``/app``; workers
skip this bootstrap there and continue using their existing remote imports.
"""

from pathlib import Path
import sys

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
WORKFLOW_GROUPS = ("data", "training", "evaluation", "submission", "monitoring")


def configure_local_imports() -> Path:
    """Return the repository root and expose local workflow helpers on ``sys.path``.

    Paths are absolute, so entrypoints can be invoked from any working directory.
    This changes Python import lookup only; it does not initialize CUDA, contact
    Modal, or alter the locations of datasets, checkpoints, and evaluation outputs.
    Repeated calls keep each path present once.
    """
    source = REPOSITORY_ROOT / "scripts"
    paths = [REPOSITORY_ROOT, source, *(source / group for group in WORKFLOW_GROUPS)]
    for path in reversed(paths):
        value = str(path)
        if value not in sys.path:
            sys.path.insert(0, value)
    return REPOSITORY_ROOT
