"""python -m pulseproof video clip.mp4 [--plot] [--debug-out o.mp4]   |   python -m pulseproof webcam"""
import argparse

from .app import run_and_report, run_webcam
from .estimator import Config


def main():
    ap = argparse.ArgumentParser(prog="python -m pulseproof")
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("video", help="analyse a video file")
    v.add_argument("path")
    v.add_argument("--plot", action="store_true")
    v.add_argument("--debug-out", help="save a copy of the video with patch circles and BPM drawn on it")
    w = sub.add_parser("webcam", help="live camera (press q to quit)")
    for p in (v, w):
        p.add_argument("--method", choices=["pos", "green"], default="pos")
        p.add_argument("--window", type=float, default=10.0, help="window length in seconds")
        p.add_argument("--no-skin-mask", action="store_true", help="turn off the skin-colour test")
    a = ap.parse_args()
    cfg = Config(method=a.method, window_s=a.window, use_skin_mask=not a.no_skin_mask)
    if a.cmd == "video":
        run_and_report(a.path, cfg, plot=a.plot, debug_out=a.debug_out)
    else:
        run_webcam(cfg)


main()
