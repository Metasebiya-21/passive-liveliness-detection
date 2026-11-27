"""Face detection with YuNet (OpenCV): the most confident face in a BGR image."""

import cv2
import numpy as np

from liveness_service.ml import RESOURCES

YUNET_MODEL = RESOURCES / "face_detection" / "face_detection_yunet_2023mar.onnx"
# YuNet misses faces that fill a large frame (e.g. a 4K selfie), so it runs on a copy at most this many px
DETECT_MAX_SIDE = 640
# YuNet boxes are x0.87 as wide and x1.18 as tall as RetinaFace's (LIVENESS_REPORT.md); the anti-spoofing models
# were trained (MiniFASNet) and evaluated on RetinaFace-shaped boxes, so get_bbox reshapes to those proportions
TO_RETINA_W, TO_RETINA_H = 1 / 0.87, 1 / 1.18


def best_face(yunet, frame_bgr):
    """YuNet's most confident face row (x, y, w, h, 5 landmarks (x, y), score) in full-resolution pixels, or None."""
    h, w = frame_bgr.shape[:2]
    s = min(1.0, DETECT_MAX_SIDE / max(h, w))
    small = cv2.resize(frame_bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else frame_bgr
    yunet.setInputSize((small.shape[1], small.shape[0]))
    _, faces = yunet.detect(small)
    if faces is None or len(faces) == 0:
        return None
    face = faces[np.argmax(faces[:, -1])].copy()
    face[:-1] /= s
    return face


class FaceDetector:
    def __init__(self, model_path=YUNET_MODEL, score_threshold=0.7):
        self.yunet = cv2.FaceDetectorYN.create(str(model_path), "", (320, 320), score_threshold)

    def get_bbox(self, img):
        """[x, y, w, h] of the most confident face, in RetinaFace's proportions, or None if no face is found."""
        face = best_face(self.yunet, img)
        if face is None:
            return None
        x, y, w, h = face[:4]
        nw, nh = w * TO_RETINA_W, h * TO_RETINA_H
        return [int(x + w / 2 - nw / 2), int(y + h / 2 - nh / 2), int(nw), int(nh)]
