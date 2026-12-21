"""Unified CLI Entry Point for LatentLab (`Why JEPA?` & `What JEPA?`).

Examples:
  python scripts/run_latentlab.py --list --summary
  python scripts/run_latentlab.py --question what_jepa --list
  python scripts/run_latentlab.py --smoke-probe articulated_latch
  python scripts/run_latentlab.py --smoke-all
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from latentlab.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
