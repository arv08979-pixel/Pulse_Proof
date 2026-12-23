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
        if not MODEL_PATH.exists() or MODEL_PATH.stat().st_size < 1_000_000:     # missing or a broken partial download
            print(f"Downloading face landmark model to {MODEL_PATH} ...")
            part = MODEL_PATH.with_suffix(".part")
            urllib.request.urlretrieve(MODEL_URL, part)
            part.replace(MODEL_PATH)                                             # only appears once fully downloaded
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


MIN_LUMA = 40   # pixels darker than this (Y channel, 0-255) are never skin


def patch_pixels(frame_bgr, cx, cy, r, min_px):
    """(rgb, ycc) arrays, one row per pixel inside the disc, or None if the disc is off-screen or too small."""
    H, W = frame_bgr.shape[:2]
    x0, y0, x1, y1 = max(cx - r, 0), max(cy - r, 0), min(cx + r + 1, W), min(cy + r + 1, H)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    crop = frame_bgr[y0:y1, x0:x1]
    yy, xx = np.ogrid[y0:y1, x0:x1]
    m = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
    if m.sum() < min_px:
        return None
    rgb = crop[m][:, ::-1].astype(np.float64)                          # BGR -> RGB
    ycc = cv2.cvtColor(crop, cv2.COLOR_BGR2YCrCb)[m].astype(np.int16)  # columns: Y, Cr, Cb
    return rgb, ycc


def estimate_skin_ref(ycc_list):
    """This person's own skin colour as (Y, Cr, Cb) medians, learned from the pixels of all patches.
    Only bright, warm pixels (Cr clearly above Cb) vote, so black/gray hair, walls and shadows do not.
    Returns None if there are not enough such pixels."""
    if not ycc_list:
        return None
    px = np.concatenate(ycc_list)
    ok = (px[:, 0] >= MIN_LUMA) & ((px[:, 1] - px[:, 2]) >= 8)
    if ok.sum() < 150:
        return None
    return np.median(px[ok], axis=0)


def skin_mask(ycc, cfg, ref=None):
    """Which pixels look like skin. With a learned reference: close to it in Cr/Cb and not much darker.
    Without one: a fixed textbook range (fallback)."""
    if ref is None:
        return ((ycc[:, 0] >= MIN_LUMA) & (ycc[:, 1] >= 133) & (ycc[:, 1] <= 173)
                & (ycc[:, 2] >= 77) & (ycc[:, 2] <= 127))
    return ((ycc[:, 0] >= max(MIN_LUMA, cfg.luma_frac * ref[0]))
            & (np.abs(ycc[:, 1] - ref[1]) <= cfg.skin_tol) & (np.abs(ycc[:, 2] - ref[2]) <= cfg.skin_tol))


def mean_skin_rgb(rgb, ycc, cfg, ref=None):
    """Mean RGB of the skin pixels of one patch, or None if the patch is not mostly skin."""
    if cfg.use_skin_mask:
        s = skin_mask(ycc, cfg, ref)
        if s.sum() < cfg.min_skin_frac * len(s):
            return None                                   # hair / beard / glasses / shadow
        rgb = rgb[s]
    return rgb.mean(axis=0)


def patch_mean_rgb(frame_bgr, cx, cy, r, cfg, ref=None):
    """One patch in one call (used by tests). PatchExtractor does the same in two passes so that the
    skin colour can be learned from all patches first."""
    px = patch_pixels(frame_bgr, cx, cy, r, cfg.min_patch_px)
    return None if px is None else mean_skin_rgb(px[0], px[1], cfg, ref)


class PatchExtractor:
    """frame -> (row, motion, patches).  row: (P,3) mean RGB per patch (NaN = unusable);
    motion: how far the face moved since the previous frame, in face-widths; patches: circles for drawing."""

    def __init__(self, cfg, landmarker=None):
        self.cfg = cfg
        self.names = list(PATCHES)
        self.landmarker = landmarker or MediaPipeLandmarker()
        self._prev_pts = None
        self._prev_g = None
        self._skin_ref = None        # this person's skin colour, learned and smoothed over time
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
            patches, pix = [], []
            for name in self.names:
                a = PATCHES[name]
                c = pts[list(a)].mean(axis=0) if isinstance(a, tuple) else pts[a]
                cx, cy = int(round(float(c[0]))), int(round(float(c[1])))
                patches.append((name, cx, cy, r))
                pix.append(patch_pixels(frame_bgr, cx, cy, r, self.cfg.min_patch_px))
            if self.cfg.use_skin_mask:                    # learn the skin colour from all patches (slow smoothing)
                new = estimate_skin_ref([p[1] for p in pix if p is not None])
                if new is not None:
                    self._skin_ref = new if self._skin_ref is None else 0.97 * self._skin_ref + 0.03 * new
            for i, p in enumerate(pix):
                if p is not None:
                    v = mean_skin_rgb(p[0], p[1], self.cfg, self._skin_ref)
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