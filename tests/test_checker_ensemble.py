from pathlib import Path

import cv2
import numpy as np
import pytest

from liveness_service.ml import lightweight
from liveness_service.ml.checker import LivenessChecker
from liveness_service.ml.ensemble import AllMustAgree

SAMPLES = Path(__file__).resolve().parents[1] / "images" / "sample"


class Fixed:
    """Stand-in model that always returns the same probabilities."""

    def __init__(self, probs):
        self.probs = np.array(probs)

    def crop(self, image, bbox):
        return image

    def predict(self, patch):
        return self.probs


def ensemble(minifasnet_probs, mn3_probs):
    e = AllMustAgree.__new__(AllMustAgree)  # skip loading real weights
    e.members = [("minifasnet", 1, [Fixed(minifasnet_probs)]), ("lightweight", 0, [Fixed(mn3_probs)])]
    return e


@pytest.mark.parametrize(
    "minifasnet, mn3, real",
    [
        ([0.1, 0.8, 0.1], [0.9, 0.1], True),  # both real
        ([0.1, 0.8, 0.1], [0.2, 0.8], False),  # MN3 vetoes (a mask)
        ([0.7, 0.2, 0.1], [0.9, 0.1], False),  # MiniFASNet vetoes (a screen)
    ],
)
def test_real_only_if_every_member_says_real(minifasnet, mn3, real):
    probs = ensemble(minifasnet, mn3).predict((None, None))
    assert (int(np.argmax(probs)) == 1) == real
    assert probs[1] == pytest.approx(min(minifasnet[1], mn3[0]))


@pytest.mark.skipif(
    not any(lightweight.MODEL_DIR.glob("*.onnx")), reason="anti-spoof-mn3.onnx not in resources/lightweight/"
)
@pytest.mark.parametrize("name, is_real", [("image_F1.jpg", False), ("image_F2.jpg", False), ("image_T1.jpg", True)])
def test_sample_images(name, is_real):
    assert LivenessChecker("ensemble").check(cv2.imread(str(SAMPLES / name))).is_real == is_real
