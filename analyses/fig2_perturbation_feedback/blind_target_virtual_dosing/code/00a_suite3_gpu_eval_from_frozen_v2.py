#!/usr/bin/env python3
"""Provide a thin command-line entry point invoking the shared frozen-ensemble evaluation runner for perturbation and virtual-dosing benchmarks.

Adds the repository source tree to the Python module path and delegates execution directly to the canonical evaluation script, keeping benchmark invocation reproducible and preventing duplicated evaluation logic across analysis packages."""
from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[4] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from shared_program.scripts.run_v2_final_release_eval import main

if __name__ == "__main__":
    raise SystemExit(main())
