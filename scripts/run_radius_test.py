"""Run the full 4-controller sim at a given loiter radius.

Usage:
    python scripts/run_radius_test.py 120
    python scripts/run_radius_test.py 240

Each invocation is a separate process so it gets its own logs/run_<timestamp>/
folder (mpc_nav.io_utils fixes run_tag at import time).
"""
import sys

import mpc_nav.config as config

config.circle_R = float(sys.argv[1])

from mpc_nav.main import main  # noqa: E402  (import after config override)

if __name__ == "__main__":
    main()
