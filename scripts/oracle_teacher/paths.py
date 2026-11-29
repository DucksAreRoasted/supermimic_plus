"""Locations of inputs and generated evaluation artifacts."""

import os
from pathlib import Path

outputs = Path(__file__).resolve().parents[2] / "outputs"
formal = Path(os.environ.get("G1_EVAL_PANEL", outputs / "formal30k-rolling-10f38d5"))
ck = Path(os.environ.get("G1_EVAL_CHECKPOINT", outputs / "support-latent-formal-30k"))
out = Path(os.environ.get("G1_TEACHER_OUTPUT", formal / "oracle-teacher-v1"))
masks = formal / "visual-causal-probe/phase-matched/masked-footprints"
