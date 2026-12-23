"""
app.py - glues face.py and estimator.py together: a streaming Pipeline, video / webcam runners, drawing.
Pipeline.feed(frame, t) is all a web app needs: it works the same for uploaded files and live camera.
"""
from __future__ import annotations

import os
import time
from collections import deque
from dataclasses import replace

import cv2
import numpy as np

from .estimator import Config, analyze_window, format_window, print_report
from .face import PatchExtractor


class Pipeline:
    def __init__(self, cfg: Config | None = None, extractor=None):
        self.cfg = cfg or Config()
        self.extractor = extractor or PatchExtractor(self.cfg)
        self.names = self.extractor.names
        self.t, self.rgb, self.motion = deque(), deque(), deque()
        self._last = -1e9

    def feed(self, frame_bgr, t):
        """Process one frame. Returns (patches_for_drawing, new_Window_or_None)."""
        row, mot, patches = self.extractor(frame_bgr, t)
        return patches, self.feed_row(row, mot, t)

    def feed_row(self, row, mot, t):
        """Same as feed() but takes the already-extracted colours, so several Pipelines (e.g. one per method)
        can share one expensive face-finding pass. Returns a new Window or None."""
        self.t.append(t); self.rgb.append(row); self.motion.append(mot)
        while self.t and self.t[0] < t - 2 * self.cfg.window_s:      # keep the buffers bounded
            self.t.popleft(); self.rgb.popleft(); self.motion.popleft()
        win = None
        if t - self._last >= self.cfg.step_s:
            self._last = t
            win = self.estimate()
        return win

    def estimate(self):
        if len(self.t) < 10:
            return None
        t = np.array(self.t)
        m = t >= t[-1] - self.cfg.window_s
        return analyze_window(t[m], np.array(self.rgb)[m], np.array(self.motion)[m], self.cfg, self.names)


def draw_overlay(frame, patches, win):
    """Green circle = patch used for the pulse, gray = not used (dropped, or lower SNR than the best few)."""
    kept = set(win.kept) if win is not None else None
    for name, cx, cy, r in patches or []:
        used = kept is None or name in kept
        cv2.circle(frame, (cx, cy), r, (0, 255, 0) if used else (150, 150, 150), 1)
    if win is None:
        txt, col = "collecting data...", (200, 200, 200)
    elif win.reliable:
        txt, col = f"{win.bpm:.0f} BPM  (SNR {win.snr_db:.1f} dB)", (0, 255, 0)
    else:
        txt, col = "no reliable pulse: " + ", ".join(win.reasons[:2]), (0, 165, 255)
    cv2.putText(frame, txt, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
    if win is not None and win.waveform is not None:               # pulse waveform strip at the bottom
        H, W = frame.shape[:2]
        wf = win.waveform / (np.abs(win.waveform).max() + 1e-9)
        xs = np.linspace(10, W - 10, len(wf)).astype(np.int32)
        ys = (H - 45 - wf * 30).astype(np.int32)
        cv2.polylines(frame, [np.stack([xs, ys], 1)], False, col, 1)
    return frame


def open_video(path):
    """Open a video robustly: try several OpenCV decoders and check that a frame can really be decoded.
    Returns (capture, fps). Exits with a plain-English explanation if nothing works."""
    path = str(path)
    if not os.path.exists(path):
        raise SystemExit(f"file not found: {path}")
    problems = []
    for name, backend in (("default", cv2.CAP_ANY), ("ffmpeg", cv2.CAP_FFMPEG),
                          ("msmf", getattr(cv2, "CAP_MSMF", cv2.CAP_ANY))):
        try:
            probe = cv2.VideoCapture(path, backend)
            ok = probe.isOpened() and probe.read()[0]
            probe.release()
        except cv2.error as e:
            problems.append(f"{name}: OpenCV error ({str(e)[:70]})")
            continue
        if ok:
            cap = cv2.VideoCapture(path, backend)
            fps = cap.get(cv2.CAP_PROP_FPS)
            return cap, (fps if fps and fps > 1 else 30.0)
        problems.append(f"{name}: could not decode the first frame")
    raise SystemExit(
        f"Could not read any frame from {path} ({os.path.getsize(path) / 1e6:.1f} MB).\n  "
        + "\n  ".join(problems)
        + "\nLikely causes: the download is incomplete/corrupt (compare the file size with the original), or the "
          "codec is not supported by this OpenCV. Try playing it in VLC; try `pip install --upgrade opencv-python`.")


def run_video(path, cfg: Config, debug_out=None, verbose=True):
    cap, fps = open_video(path)
    pipe, windows, writer, last, i = Pipeline(cfg), [], None, None, 0
    while True:
        try:
            ok, frame = cap.read()
        except cv2.error as e:
            print(f"warning: OpenCV failed at frame {i} ({str(e)[:60]}). The file may be incomplete; "
                  f"continuing with the {i} frames read so far.")
            break
        if not ok:
            break
        patches, win = pipe.feed(frame, i / fps)
        if win is not None:
            windows.append(win); last = win
            if verbose:
                print(format_window(win))
        if debug_out:
            if writer is None:
                writer = cv2.VideoWriter(debug_out, cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                         (frame.shape[1], frame.shape[0]))
            writer.write(draw_overlay(frame, patches, last))
        i += 1
    cap.release()
    if writer:
        writer.release()
    if verbose:
        ex = pipe.extractor
        print(f"read {i} frames ({i / fps:.1f} s at {fps:.0f} fps); "
              f"rejected {ex.n_rejected}/{ex.n_frames} (head jumps / brightness steps)")
        if not windows:
            print(f"no analysis windows produced: the video is shorter than ~{0.8 * cfg.window_s:.0f} s "
                  f"(try --window 8) or no face was found.")
    return windows


def run_video_methods(path, cfg: Config, methods=("pos", "green")):
    """Analyse one video with several methods using a single face-finding pass.
    Returns {method: [Window, ...]}."""
    cap, fps = open_video(path)
    extractor = PatchExtractor(cfg)
    pipes = {m: Pipeline(replace(cfg, method=m), extractor) for m in methods}
    out, i = {m: [] for m in methods}, 0
    while True:
        try:
            ok, frame = cap.read()
        except cv2.error:
            break
        if not ok:
            break
        row, mot, _ = extractor(frame, i / fps)
        for m, pipe in pipes.items():
            win = pipe.feed_row(row, mot, i / fps)
            if win is not None:
                out[m].append(win)
        i += 1
    cap.release()
    return out


def run_webcam(cfg: Config):
    cap = cv2.VideoCapture(0)
    pipe, last, t0 = Pipeline(cfg), None, time.time()
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        patches, win = pipe.feed(frame, time.time() - t0)
        if win is not None:
            print(format_window(win)); last = win
        cv2.imshow("PulseProof (q to quit)", draw_overlay(frame, patches, last))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release(); cv2.destroyAllWindows()


def plot_windows(windows):
    import matplotlib.pyplot as plt
    if not windows:
        print("nothing to plot"); return
    t = [w.t_end for w in windows]
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.5))
    ax[0].scatter(t, [w.bpm or np.nan for w in windows],
                  c=["g" if w.reliable else "lightgray" for w in windows], s=14)
    ax[0].set(title="BPM (green = reliable)", xlabel="s")
    ax[1].plot(t, [w.snr_db for w in windows]); ax[1].axhline(Config.min_snr_db, ls="--", c="r")
    ax[1].set(title="SNR (dB)", xlabel="s")
    last = next((w for w in reversed(windows) if w.freqs is not None), None)
    if last is not None:
        ax[2].plot(last.freqs * 60, last.power); ax[2].set(title="spectrum, last window", xlabel="BPM")
    plt.tight_layout(); plt.show()


def run_and_report(path, cfg, plot=False, debug_out=None):
    windows = run_video(path, cfg, debug_out)
    print_report(windows, cfg)
    if plot:
        plot_windows(windows)
    return windows
