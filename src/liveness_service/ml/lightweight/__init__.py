"""MN3 from kprokofi/light-weight-face-anti-spoofing: a MobileNetV3 trained on CelebA-Spoof, one model on the face
box. Runs its ONNX export (anti-spoof-mn3.onnx) with OpenCV DNN, so it needs no torch and runs on CPU only."""
from pathlib import Path

import cv2
import numpy as np

from liveness_service.ml import RESOURCES

MODEL_DIR = RESOURCES / "lightweight"
REAL_LABEL = 0  # classes: 0 = real, 1 = spoof
SIZE = 128
# input normalisation of the MN3 training config (img_norm_cfg), applied to 0-1 RGB
MEAN = np.array([0.5931, 0.4690, 0.4229])
STD = np.array([0.2471, 0.2214, 0.2157])


class MN3Model:
    def __init__(self, path):
        self.net = cv2.dnn.readNetFromONNX(str(path))

    def crop(self, image, bbox):
        """The face box itself (no margin, as in the repo's demo), resized to SIZE x SIZE. Stays BGR uint8."""
        x, y, w, h = bbox
        return cv2.resize(image[max(0, y):y + h, max(0, x):x + w], (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)

    def predict(self, patch):
        """patch: BGR uint8 SIZE x SIZE. Returns [p_real, p_spoof] (the export ends in a softmax)."""
        x = (patch[:, :, ::-1] / 255.0 - MEAN) / STD
        self.net.setInput(x.transpose(2, 0, 1)[None].astype(np.float32))
        return self.net.forward()[0]


def load(model_dir, device_id=0):
    return [MN3Model(p) for p in sorted(Path(model_dir).glob("*.onnx"))]
