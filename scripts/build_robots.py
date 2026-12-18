#!/usr/bin/env python3
"""Generate the bundled robot models (``assets/urdf/*.urdf``).

    python scripts/build_robots.py

The models are written by ``robotsim.robotgen``: edit the numbers there and
re-run this script; do not edit the URDF files. Arms with another tool head
or other joint limits are generated when they are asked for (see
``robotsim.design``), so only the two stock models live in ``assets``.
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from robotsim.robotgen import write_stock_models  # noqa: E402

OUT_DIR = os.path.join(ROOT, "assets", "urdf")


def main() -> None:
    for path in write_stock_models(OUT_DIR):
        print(f"wrote {os.path.relpath(path)}")


if __name__ == "__main__":
    main()
