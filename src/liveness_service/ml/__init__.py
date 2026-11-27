"""Liveness ML. Each anti-spoofing implementation is a subpackage (minifasnet, ...) exposing MODEL_DIR, REAL_LABEL
and load(model_dir, device_id) -> models with crop(image, bbox) and predict(patch); checker.py picks one by name."""

from pathlib import Path

# shortcut: resolves to <repo>/resources, so it only works from a source checkout / editable install;
# pass model_dir and detector_path explicitly (or ship weights as package data) when deploying a wheel.
RESOURCES = Path(__file__).resolve().parents[3] / "resources"
