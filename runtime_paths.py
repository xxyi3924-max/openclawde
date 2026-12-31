"""Filesystem roots are selected once, before a worker imports the runtime."""

import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
MANAGED = "OPENCLAWDE_STATE_DIR" in os.environ

if MANAGED and not (os.environ.get("OPENCLAWDE_STATE_DIR") and os.environ.get("OPENCLAWDE_WORKSPACE")):
    raise ValueError("Set both private state and workspace directories for each managed job.")

STATE_DIR = Path(os.environ.get("OPENCLAWDE_STATE_DIR") or PROJECT_DIR / "memory").resolve()
WORKSPACE = Path(os.environ.get("OPENCLAWDE_WORKSPACE") or PROJECT_DIR / "workspace").resolve()

if MANAGED and (STATE_DIR.is_relative_to(WORKSPACE) or WORKSPACE.is_relative_to(STATE_DIR)):
    raise ValueError("Keep private job state separate from its workspace.")
