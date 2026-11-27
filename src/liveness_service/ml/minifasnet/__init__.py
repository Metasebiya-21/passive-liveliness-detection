"""MiniFASNet (Minivision Silent-Face-Anti-Spoofing): an ensemble of small CNNs, one per crop scale.
Needs the `minifasnet` extra (torch)."""

from pathlib import Path

import torch

from liveness_service.ml import RESOURCES
from liveness_service.ml.minifasnet.predictor import AntiSpoofModel

MODEL_DIR = RESOURCES / "anti_spoof_models"
REAL_LABEL = 1  # classes: 0 = print attack, 1 = real, 2 = screen attack


def load(model_dir, device_id=0):
    """One AntiSpoofModel per .pth in model_dir (each filename carries its crop scale and input size)."""
    device = torch.device(f"cuda:{device_id}" if torch.cuda.is_available() else "cpu")
    return [AntiSpoofModel(p, device) for p in sorted(Path(model_dir).glob("*.pth"))]
