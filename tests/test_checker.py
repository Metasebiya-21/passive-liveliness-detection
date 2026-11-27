from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from liveness_service.ml.checker import LivenessChecker
from liveness_service.ml.minifasnet.predictor import AntiSpoofModel
from tests.notebooks import training

MultiFTNet = training("model")["MultiFTNet"]

SAMPLES = Path(__file__).resolve().parents[1] / "images" / "sample"


@pytest.fixture(scope="module")
def checker():
    return LivenessChecker("minifasnet")


# scores recorded on the reshaped YuNet box (OpenCV 4.x); the tolerance allows ~1px box shifts across OpenCV
# versions but catches real breakage. On upstream's RetinaFace box they were 0.732, 0.817, 0.994.
@pytest.mark.parametrize(
    "name, is_real, score",
    [
        ("image_F1.jpg", False, 0.566),
        ("image_F2.jpg", False, 0.977),
        ("image_T1.jpg", True, 0.992),
    ],
)
def test_sample_images(checker, name, is_real, score):
    result = checker.check(cv2.imread(str(SAMPLES / name)))
    assert result.is_real == is_real
    assert result.score == pytest.approx(score, abs=0.02)


def test_no_face_returns_none(checker):
    assert checker.check(np.full((640, 480, 3), 128, np.uint8)) is None


def test_loads_checkpoint_saved_by_training(tmp_path):
    # training saves DataParallel(MultiFTNet).state_dict() under a name parse_model_name understands
    path = tmp_path / "1_2026-11-24-10-30-iter-30_80x80_MiniFASNetV2SE.pth"
    torch.save(torch.nn.DataParallel(MultiFTNet(conv6_kernel=(5, 5))).state_dict(), path)
    probs = AntiSpoofModel(path, torch.device("cpu")).predict(np.zeros((80, 80, 3), np.uint8))
    assert probs.shape == (3,)
