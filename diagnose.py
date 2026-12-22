"""
diagnose.py - find out WHERE Python crashes. Each step prints before it runs, so the last line printed
before a crash tells you which step killed it.

    python diagnose.py path\to\vid.avi
"""
import os
import platform
import sys


def say(msg):
    print(msg, flush=True)


if len(sys.argv) < 2:
    raise SystemExit("usage: python diagnose.py path\\to\\video")
path = sys.argv[1]

say("STEP 1  versions")
import numpy as np
import cv2
say(f"        python {platform.python_version()} on {platform.system()}, numpy {np.__version__}, opencv {cv2.__version__}")
try:
    from importlib.metadata import distributions
    cv_pkgs = sorted({d.metadata["Name"] for d in distributions() if "opencv" in (d.metadata["Name"] or "").lower()})
    say(f"        installed OpenCV packages: {cv_pkgs}")
    if len(cv_pkgs) > 1:
        say("        !! more than one OpenCV package installed: this can crash Python. Uninstall all, install only "
            "opencv-contrib-python.")
except Exception as e:
    say(f"        (could not list packages: {e})")

say("STEP 2  file")
if not os.path.exists(path):
    raise SystemExit(f"file not found: {path}")
say(f"        {os.path.getsize(path) / 1e6:.1f} MB")

say("STEP 3  read every frame with OpenCV only (no mediapipe)")
cap = cv2.VideoCapture(path)
say(f"        opened={cap.isOpened()} fps={cap.get(cv2.CAP_PROP_FPS):.1f} "
    f"frames={cap.get(cv2.CAP_PROP_FRAME_COUNT):.0f} size={cap.get(cv2.CAP_PROP_FRAME_WIDTH):.0f}x{cap.get(cv2.CAP_PROP_FRAME_HEIGHT):.0f}")
n, first = 0, None
while True:
    ok, fr = cap.read()
    if not ok:
        break
    if first is None:
        first = fr
        say(f"        first frame: shape={fr.shape} dtype={fr.dtype}")
    n += 1
    if n % 300 == 0:
        say(f"        ...{n} frames")
cap.release()
say(f"        read {n} frames OK")
if first is None:
    raise SystemExit("no frames could be read: the video file is broken or unsupported (try another subject, or VLC).")

say("STEP 4  import mediapipe")
import mediapipe
say(f"        mediapipe {mediapipe.__version__}")

say("STEP 5  load the face landmark model (downloads ~4 MB the first time)")
from pathlib import Path
mp_path = Path(__file__).resolve().parent / "pulseproof" / "face_landmarker.task"
say(f"        model file: {mp_path.stat().st_size / 1e6:.1f} MB" if mp_path.exists() else "        model file: not downloaded yet")
try:
    from pulseproof.face import MediaPipeLandmarker
    lm = MediaPipeLandmarker()
except Exception as e:
    raise SystemExit(f"model load failed (an ordinary error, not a crash): {e}")

say("STEP 6  find the face in the first 30 frames")
cap = cv2.VideoCapture(path)
found = 0
for i in range(30):
    ok, fr = cap.read()
    if not ok:
        break
    found += lm.detect(fr, i / 30) is not None
cap.release()
say(f"        face found in {found}/30 frames")

say("STEP 7  write a test video with OpenCV (only needed for --debug-out)")
h, w = first.shape[:2]
out = cv2.VideoWriter("diagnose_test.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
for _ in range(30):
    out.write(first)
out.release()
say("        wrote diagnose_test.mp4")
say("\nNo crash. If the real command still crashes, the problem is later in the run: tell me the last line printed.")