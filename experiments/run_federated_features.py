"""Compatibility entry point for the grouped feature-based experiment.

The former implementation split by image and selected checkpoints using test
metrics. New runs are delegated to the grouped, validation-only logistic
comparison. See ``--help`` for the supported options.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

from run_logistic_extractor_comparison import main  # noqa: E402


if __name__ == "__main__":
    main()
