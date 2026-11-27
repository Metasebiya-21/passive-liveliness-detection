from pathlib import Path

import cv2
import numpy as np
import pytest

from liveness_service.core.settings import Settings
from liveness_service.ml.colour_challenge.regions import FaceRegions

REPO = Path(__file__).resolve().parents[1]
FACE = REPO / "images" / "sample" / "image_T1.jpg"  # 480x640 photo, face about a third of the frame


@pytest.fixture(scope="module")
def regions():
    return FaceRegions(REPO / Settings.model_fields["yunet_model_path"].default,
                       Settings.model_fields["yunet_score_threshold"].default)


def test_finds_face_that_fills_a_4k_frame(regions):
    # at full 2160x3840, YuNet alone finds no face here
    skin, background = regions.measure(cv2.resize(cv2.imread(str(FACE)), (2160, 3840)))
    assert skin is not None and background is not None


def test_measurement_does_not_depend_on_resolution(regions):
    small = cv2.imread(str(FACE))
    skin_small, bg_small = regions.measure(small)
    skin_4k, bg_4k = regions.measure(cv2.resize(small, (2160, 3840)))
    # same photo, same regions: mean colours agree within a few levels
    assert np.allclose(skin_small, skin_4k, atol=6) and np.allclose(bg_small, bg_4k, atol=6)
