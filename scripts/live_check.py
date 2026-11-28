"""Live real/spoof on a webcam: face box + verdict drawn on every frame. Press q or Esc to quit.
usage: uv run --all-extras python scripts/live_check.py [camera index or video file, default 0] [backend]

The verdict is a strict majority over the last WINDOW frames with a face (as check_video decides a clip), so it
doesn't flicker frame to frame. This is the passive single-image check only, not the colour challenge.
On macOS, allow camera access for your terminal (System Settings > Privacy & Security > Camera).
"""

import sys
from collections import deque

import cv2

from liveness_service.ml.checker import DEFAULT_BACKEND, LivenessChecker

WINDOW = 15  # ~0.5 s at 30 fps
GREEN, RED, GREY = (0, 200, 0), (0, 0, 230), (160, 160, 160)


def annotate(checker, frame, recent):
    """Check one BGR frame, append its vote to `recent` (a deque), draw box + verdict on the frame in place."""
    result = checker.check(frame)
    if result is None:
        text, colour = "no face", GREY
    else:
        recent.append(result.is_real)
        real = sum(recent) * 2 > len(recent)  # strict majority: a tie counts as spoof
        text, colour = f"{'REAL' if real else 'SPOOF'}  {sum(recent)}/{len(recent)} frames real", GREEN if real else RED
        x, y, w, h = result.bbox
        cv2.rectangle(frame, (x, y), (x + w, y + h), colour, max(2, frame.shape[1] // 300))
    scale = frame.shape[1] / 640  # same apparent size on a 640 px webcam and a 4K clip
    org = (int(16 * scale), int(40 * scale))
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, max(2, int(2 * scale)), cv2.LINE_AA)
    return result


def main():
    source = sys.argv[1] if len(sys.argv) > 1 else "0"
    checker = LivenessChecker(sys.argv[2] if len(sys.argv) > 2 else DEFAULT_BACKEND)
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        sys.exit(f"could not open {source!r} (camera permission? another app using it?)")
    recent = deque(maxlen=WINDOW)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            annotate(checker, frame, recent)
            cv2.imshow(f"liveness ({checker.backend}) - q to quit", frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
