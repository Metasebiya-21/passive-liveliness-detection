from pathlib import Path

import cv2
import numpy as np
import pytest

from liveness_service.ml import lightweight
from liveness_service.ml.checker import LivenessChecker

SAMPLES = Path(__file__).resolve().parents[1] / "images" / "sample"
pytestmark = pytest.mark.skipif(not any(lightweight.MODEL_DIR.glob("*.onnx")),
                                reason="anti-spoof-mn3.onnx not in resources/lightweight/")


@pytest.fixture(scope="module")
def checker():
    return LivenessChecker("lightweight")


# scores recorded with OpenCV 4.x on these samples
@pytest.mark.parametrize("name, is_real, score", [
    ("image_F1.jpg", False, 0.999),
    ("image_F2.jpg", False, 0.686),
    ("image_T1.jpg", True, 0.988),
])
def test_sample_images(checker, name, is_real, score):
    result = checker.check(cv2.imread(str(SAMPLES / name)))
    assert result.is_real == is_real
    assert result.score == pytest.approx(score, abs=0.02)


def test_no_face_returns_none(checker):
    assert checker.check(np.full((640, 480, 3), 128, np.uint8)) is None
