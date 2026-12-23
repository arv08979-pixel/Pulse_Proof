"""
selftest.py - checks the whole pipeline on synthetic data. No camera, no face model, no downloads.
    python selftest.py
"""
import numpy as np

import eval_ubfc
from pulseproof import Config, analyze_window, report
from pulseproof.app import Pipeline
from pulseproof.face import PATCHES, PatchExtractor, estimate_skin_ref, mean_skin_rgb, patch_mean_rgb, patch_pixels

rng = np.random.default_rng(0)
cfg = Config()
FS, T, N = 30.0, 12.0, 6
NAMES = list(PATCHES)[:N]
t = np.arange(0, T, 1 / FS)
CALM = np.full(len(t), 0.002)


def traces(bpm, amp, noisy=(), flicker=None):
    """(T,N,3) fake colour traces. noisy = patches with no pulse (hair-like). flicker = (bpm, amp) interference."""
    base = np.array([180.0, 130.0, 110.0])
    w = np.array([0.3, 1.0, 0.5])
    wave = amp * np.sin(2 * np.pi * bpm / 60 * t)[:, None]
    if flicker:
        wave = wave + flicker[1] * np.sin(2 * np.pi * flicker[0] / 60 * t)[:, None]
    drift = 1 + 0.02 * np.sin(2 * np.pi * 0.05 * t)[:, None]
    return np.stack([base * drift + (rng.normal(0, 0.6, (len(t), 3)) if k in noisy
                                     else wave * w * base + rng.normal(0, 0.15, (len(t), 3)))
                     for k in range(N)], axis=1)


def check(name, ok, detail=""):
    print(("PASS  " if ok else "FAIL  ") + name + (f"  [{detail}]" if detail else ""))
    assert ok, name


# --- 1. signal chain recovers a known heart rate, both methods ---------------------------------
for method in ("pos", "green"):
    c = Config(method=method)
    for bpm in (55, 72, 110):
        w = analyze_window(t, traces(bpm, 0.004), CALM, c, NAMES)
        check(f"{method}: {bpm} BPM recovered", abs(w.bpm - bpm) < 4 and w.reliable, f"est {w.bpm:.1f}, snr {w.snr_db:.1f} dB")

# --- 2. adaptive patch choice: noisy 'hair' patches are not used --------------------------------
w = analyze_window(t, traces(72, 0.004, noisy=(0, 1)), CALM, cfg, NAMES)
check("2 of 6 patches are hair-like: still right, and they are not kept",
      abs(w.bpm - 72) < 4 and w.reliable and not ({NAMES[0], NAMES[1]} & set(w.kept)), f"kept {w.kept}")

# --- 3. honest failure modes ---------------------------------------------------------------------
w = analyze_window(t, traces(72, 0.0), CALM, cfg, NAMES)
check("no pulse -> not reliable, evidence none", (not w.reliable) and w.evidence == "none", f"snr {w.snr_db:.1f} dB")
w = analyze_window(t, traces(72, 0.004), np.full(len(t), 0.05), cfg, NAMES)
check("fast motion -> not usable", (not w.usable) and "too much motion" in w.reasons)
w = analyze_window(t, traces(72, 0.004, flicker=(127, 0.012)), CALM, cfg, NAMES)
check("a stronger 127 BPM flicker beats the pulse (known limit, so must not look reliable-and-right)",
      abs(w.bpm - 127) < 4, f"est {w.bpm:.1f}")

# --- 4. video-level report -----------------------------------------------------------------------
good = [analyze_window(t, traces(72, 0.004), CALM, cfg, NAMES) for _ in range(5)]
none = [analyze_window(t, traces(72, 0.0), CALM, cfg, NAMES) for _ in range(5)]
mov = [analyze_window(t, traces(72, 0.004), np.full(len(t), 0.05), cfg, NAMES) for _ in range(5)]
got = [report(x, cfg)["pulse_evidence"] for x in (good, none, mov)]
check("report: clean=strong, no pulse=none, constant motion=inconclusive", got == ["strong", "none", "inconclusive"], str(got))

# --- 5. face patches: skin vs hair, frame rejection ----------------------------------------------
img = np.zeros((100, 100, 3), np.uint8); img[:] = (110, 130, 180)            # skin-ish (BGR)
v = patch_mean_rgb(img, 50, 50, 10, cfg)
check("skin patch returns its colour", v is not None and abs(v[0] - 180) < 2 and abs(v[1] - 130) < 2, str(v))
img[40:60, 40:60] = (20, 25, 30)                                               # dark 'hair' over the patch
check("hair patch is dropped", patch_mean_rgb(img, 50, 50, 10, cfg) is None)


class FakeLandmarker:
    """Stands in for MediaPipe: fixed landmark layout with a little jitter, or no face."""
    def __init__(self, lose=0.0, seed=1):
        r = np.random.default_rng(seed)
        self.base = r.uniform(0.2, 0.8, (478, 2)).astype(np.float32)
        self.base[234] = [0.2, 0.5]; self.base[454] = [0.8, 0.5]
        self.lose, self.rng = lose, np.random.default_rng(seed + 1)

    def detect(self, frame, t):
        if self.rng.random() < self.lose:
            return None
        return self.base + self.rng.normal(0, 0.0003, self.base.shape).astype(np.float32)

    def px(self, name, w=640, h=480):
        a = PATCHES[name]
        c = self.base[list(a)].mean(0) if isinstance(a, tuple) else self.base[a]
        return int(c[0] * w), int(c[1] * h)


ex = PatchExtractor(cfg, landmarker=FakeLandmarker())
row = np.tile([180.0, 130.0, 110.0], (len(PATCHES), 1))
a = ex._reject(row, 0.001); b = ex._reject(row * 1.005, 0.001); jump = ex._reject(row * 1.10, 0.001)
ex._prev_g = None; ex._reject(row, 0.001); moved = ex._reject(row, 0.05)
check("frame rejection: normal frames pass, brightness step and head jump are rejected",
      (not a) and (not b) and jump and moved)


# --- 5b. skin colour is learned per person: skin tones and lighting cast accepted, hair and walls dropped ---------
SKIN = {"light skin": (150, 170, 225), "medium skin": (110, 130, 180), "dark skin": (60, 85, 120),
        "bluish light on skin": (153, 139, 170)}                              # BGR
OTHER = {"black hair": (20, 25, 30), "brown hair": (30, 50, 80), "dark gray hair": (45, 45, 45),
         "gray wall": (128, 128, 128), "white wall": (230, 230, 230)}
for sname, sbgr in SKIN.items():
    scene = np.zeros((100, 400, 3), np.uint8)
    for k in range(3):                                   # three skin patches ...
        scene[:, k * 100:(k + 1) * 100] = sbgr
    for oname, obgr in OTHER.items():
        scene[:, 300:] = obgr                            # ... and one distractor patch
        pix = [patch_pixels(scene, 50 + 100 * k, 50, 20, cfg.min_patch_px) for k in range(4)]
        ref = estimate_skin_ref([p[1] for p in pix])
        got = [mean_skin_rgb(p[0], p[1], cfg, ref) for p in pix]
        skin_ok = all(g is not None and np.allclose(g, sbgr[::-1], atol=2) for g in got[:3]) and got[3] is None
        check(f"learned skin colour: {sname:21s} kept, {oname:14s} dropped", skin_ok)
fixed_only = patch_mean_rgb(np.full((100, 100, 3), SKIN["bluish light on skin"], np.uint8), 50, 50, 20, cfg)
check("(the fixed textbook range alone would have dropped the bluish-lit skin)", fixed_only is None)

# --- 6. whole pipeline on synthetic video frames -----------------------------------------------
def run_fake_video(amp, lose=0.0, hair=(), seconds=14, bpm=72):
    fake = FakeLandmarker(lose=lose)
    pipe = Pipeline(cfg, PatchExtractor(cfg, landmarker=fake))
    rr, wins = np.random.default_rng(5), []
    for i in range(int(seconds * 30)):
        tt = i / 30
        g = 130 + amp * np.sin(2 * np.pi * bpm / 60 * tt) + rr.normal(0, 0.25)
        frame = np.zeros((480, 640, 3), np.uint8); frame[:] = (110, np.clip(g, 0, 255), 180)
        for name in hair:                                                     # dark hair over those patches
            cx, cy = fake.px(name); frame[max(cy - 40, 0):cy + 40, max(cx - 40, 0):cx + 40] = (20, 25, 30)
        _, win = pipe.feed(frame, tt)
        if win:
            wins.append(win)
    return wins


wins = run_fake_video(0.6, hair=("forehead", "forehead_l", "forehead_r"))
check("pipeline end-to-end: 72 BPM found, hair-covered forehead patches never kept",
      wins[-1].reliable and abs(wins[-1].bpm - 72) < 3 and not ({"forehead", "forehead_l", "forehead_r"} & set(wins[-1].kept)),
      f"est {wins[-1].bpm:.1f}, kept {wins[-1].kept}")
check("pipeline end-to-end: no pulse -> evidence none", report(run_fake_video(0.0), cfg)["pulse_evidence"] == "none")
check("pipeline end-to-end: face lost 60% of the time -> inconclusive",
      report(run_fake_video(0.6, lose=0.6), cfg)["pulse_evidence"] == "inconclusive")

# --- 7. UBFC scoring helper --------------------------------------------------------------------
gt_t = np.arange(0, 60, 0.033); gt_hr = np.full(len(gt_t), 70.0)
class W:  # minimal stand-in for a Window
    def __init__(self, t_end, bpm, reliable): self.t_end, self.bpm, self.reliable = t_end, bpm, reliable
rows = eval_ubfc.compare([W(15, 72.0, True), W(16, 90.0, False)], gt_t, gt_hr, 10.0)
s = eval_ubfc.summarize(rows)
check("UBFC scoring: errors 2 and 20 BPM -> MAE 11, reliable-only MAE 2",
      abs(s["mae_all"] - 11) < 1e-6 and abs(s["mae_reliable"] - 2) < 1e-6, str(s))

# --- 7b. ground-truth glitches must not move the reference; table() carries the diagnostics -----------
gt_glitchy = gt_hr.copy(); gt_glitchy[100:112] = 0.0; gt_glitchy[300:306] = 250.0     # oximeter dropouts and spikes
check("ground truth uses the median: zeros and spikes in the oximeter data are ignored",
      eval_ubfc.gt_in_window(gt_t, gt_glitchy, 15.0, 10.0) == 70.0)
tab = eval_ubfc.table(good, np.arange(0, 12, 1 / 30), np.full(360, 72.0), 10.0)
check("table(): estimate, truth, error and diagnostics per window",
      len(tab) == 5 and abs(tab[0]["err"]) < 4 and {"snr", "agree", "motion", "kept", "reliable"} <= set(tab[0]), str(tab[0]["err"]))

print("\nall tests passed")
