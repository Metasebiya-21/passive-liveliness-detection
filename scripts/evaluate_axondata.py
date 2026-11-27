"""Run lightweight (MN3) and MiniFASNet on every AxonLabs file; write per-frame p_real to a CSV.
usage: uv run python scripts/evaluate_axondata.py datasets/axondata var/axondata_frames.csv  (~7 min on CPU)
The CSV holds no images, but keep it local: file names come from a CC BY-NC dataset."""

import csv
import sys
from pathlib import Path

import cv2
import numpy as np

from liveness_service.ml.checker import LivenessChecker

IMAGE_EXT, VIDEO_EXT = {".jpg", ".jpeg", ".png"}, {".mp4", ".mov"}
MAX_FRAMES = 10


def frames(path):
    """Same sampling as LivenessChecker.check_video: MAX_FRAMES frames spread across the clip."""
    if path.suffix.lower() in IMAGE_EXT:
        yield cv2.imread(str(path))
        return
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, total // MAX_FRAMES) if total > 0 else 5
    index = sampled = 0
    while sampled < MAX_FRAMES:
        ok, frame = cap.read()
        if not ok:
            break
        if index % step == 0:
            sampled += 1
            yield frame
        index += 1
    cap.release()


def p_real(checker, frame, bbox):
    probs = np.mean([m.predict(m.crop(frame, bbox)) for m in checker.models], axis=0)
    return float(probs[checker.real_label])


root, out = Path(sys.argv[1]), Path(sys.argv[2])
checkers = [LivenessChecker("lightweight"), LivenessChecker("minifasnet")]
detector = checkers[0].detector  # both use the same RetinaFace detector
files = sorted(p for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXT | VIDEO_EXT)
with out.open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["category", "file", "genuine", "frame", "face", "p_real_lightweight", "p_real_minifasnet"])
    for n, path in enumerate(files, 1):
        rel = path.relative_to(root)
        category = rel.parts[0]
        genuine = category == "Selfies" or (len(rel.parts) > 2 and rel.parts[1] == "Real")
        for i, frame in enumerate(frames(path)):
            bbox = detector.get_bbox(frame)
            row = [category, str(rel), int(genuine), i, int(bbox is not None)]
            row += [round(p_real(c, frame, bbox), 4) for c in checkers] if bbox else ["", ""]
            w.writerow(row)
        print(f"{n}/{len(files)} {rel}", flush=True)
