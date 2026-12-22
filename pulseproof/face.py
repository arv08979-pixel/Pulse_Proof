"""
face.py - find the face, cut out small skin patches, return their mean colour for every frame.

Patches are small discs centred on face-mesh landmarks. Not every patch works on every person (hair, beard,
glasses), so a patch that is not mostly skin-coloured is dropped for that frame, and estimator.py keeps only
the best few patches per window. That is how the choice of skin regions adapts to each person.
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

import cv2
import numpy as np

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/latest/face_landmarker.task")
MODEL_PATH = Path(__file__).resolve().parent / "face_landmarker.task"

# name -> landmark index (a tuple = midpoint of those landmarks). Check them visually with --debug-out.
PATCHES = {
    "forehead":    (151, 9),
    "forehead_l":  (108, 105),
    "forehead_r":  (337, 334),
    "nose":        197,
    "cheek_l":     50,
    "cheek_r":     280,
    "cheek_l_low": 205,
    "cheek_r_low": 425,
    "cheek_l_in":  101,
    "cheek_r_in":  330,
    "chin":        200,
}
FACE_WIDTH = (234, 454)   # landmarks at the left/right edge of the face: used as the unit of length


class MediaPipeLandmarker:
    """Thin wrapper so nothing else touches mediapipe. detect() returns (478,2) normalised points or None."""

    def __init__(self):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        if not MODEL_PATH.exists():
            print(f"Downloading face landmark model to {MODEL_PATH} ...")
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        opts = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
            running_mode=vision.RunningMode.VIDEO, num_faces=1,
            min_face_detection_confidence=0.5, min_tracking_confidence=0.5)
        self._mp = mp
        self._lm = vision.FaceLandmarker.create_from_options(opts)
        self._last_ts = -1

    def detect(self, frame_bgr, t):
        ts = max(int(t * 1000), self._last_ts + 1)          # mediapipe needs strictly increasing ms
        self._last_ts = ts
        rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        res = self._lm.detect_for_video(self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb), ts)
        if not res.face_landmarks:
            return None
        return np.array([[p.x, p.y] for p in res.face_landmarks[0]], np.float32)


def patch_mean_rgb(frame_bgr, cx, cy, r, cfg):
    """Mean RGB of the skin pixels inside a disc, or None if the patch is not (mostly) skin."""
    H, W = frame_bgr.shape[:2]
    x0, y0, x1, y1 = max(cx - r, 0), max(cy - r, 0), min(cx + r + 1, W), min(cy + r + 1, H)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    crop = frame_bgr[y0:y1, x0:x1]
    yy, xx = np.ogrid[y0:y1, x0:x1]
    m = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
    if m.sum() < cfg.min_patch_px:
        return None
    if cfg.use_skin_mask:
        ycc = cv2.cvtColor(crop, cv2.COLOR_BGR2YCrCb)
        skin = (ycc[..., 1] >= 133) & (ycc[..., 1] <= 173) & (ycc[..., 2] >= 77) & (ycc[..., 2] <= 127)
        if (m & skin).sum() < cfg.min_skin_frac * m.sum():
            return None                                   # hair / beard / glasses / shadow
        m = m & skin
    return crop[m][:, ::-1].astype(np.float64).mean(axis=0)   # BGR -> RGB


class PatchExtractor:
    """frame -> (row, motion, patches).  row: (P,3) mean RGB per patch (NaN = unusable);
    motion: how far the face moved since the previous frame, in face-widths; patches: circles for drawing."""

    def __init__(self, cfg, landmarker=None):
        self.cfg = cfg
        self.names = list(PATCHES)
        self.landmarker = landmarker or MediaPipeLandmarker()
        self._prev_pts = None
        self._prev_g = None
        self.n_frames = self.n_rejected = 0

    def __call__(self, frame_bgr, t):
        h, w = frame_bgr.shape[:2]
        pts = self.landmarker.detect(frame_bgr, t)
        row = np.full((len(self.names), 3), np.nan)
        motion, patches = np.nan, None
        if pts is not None:
            pts = pts * np.array([w, h], np.float32)
            fw = float(np.linalg.norm(pts[FACE_WIDTH[0]] - pts[FACE_WIDTH[1]])) + 1e-6
            if self._prev_pts is not None:
                motion = float(np.linalg.norm(pts - self._prev_pts, axis=1).mean() / fw)
            self._prev_pts = pts
            r = max(int(self.cfg.patch_radius * fw), 3)
            patches = []
            for i, name in enumerate(self.names):
                a = PATCHES[name]
                c = pts[list(a)].mean(axis=0) if isinstance(a, tuple) else pts[a]
                cx, cy = int(round(float(c[0]))), int(round(float(c[1])))
                patches.append((name, cx, cy, r))
                v = patch_mean_rgb(frame_bgr, cx, cy, r, self.cfg)
                if v is not None:
                    row[i] = v
        else:
            self._prev_pts = None
        self.n_frames += 1
        if self._reject(row, motion):
            row[:] = np.nan
            self.n_rejected += 1
        return row, motion, patches

    def _reject(self, row, motion):
        """Frame-level rejection: a sudden head jump, or a brightness step (auto-exposure / flicker).
        A real pulse changes brightness by ~0.5%, so a >5% jump between frames is never pulse."""
        bad = (not np.isnan(motion)) and motion > self.cfg.max_frame_motion
        g = row[:, 1]
        if self._prev_g is not None:
            both = np.isfinite(g) & np.isfinite(self._prev_g)
            if both.sum() >= 2:
                ratio = np.median(g[both] / (self._prev_g[both] + 1e-9))
                if abs(ratio - 1) > self.cfg.max_brightness_jump:
                    bad = True
        if np.isfinite(g).any():
            self._prev_g = g.copy()
        return bool(bad)
