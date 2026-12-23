"""
estimator.py - turns one window of per-patch colour traces into a heart-rate estimate and quality numbers.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import dsp


@dataclass
class Config:
    # --- analysis window ---
    method: str = "pos"            # "pos" or "green"
    window_s: float = 10.0
    step_s: float = 1.0
    top_k: int = 3                 # keep the best k patches per window (adapts to hair/beard/glasses)
    min_patches: int = 3           # need at least this many usable patches
    min_valid_frac: float = 0.8    # a patch needs data in this fraction of the window's frames
    # --- quality gates (heuristic guesses: calibrate on real data) ---
    max_motion: float = 0.30       # face-widths per second (80th percentile)
    min_fps: float = 15.0
    min_snr_db: float = 2.0        # 'strong' evidence
    weak_snr_db: float = -2.0      # 'weak' evidence
    min_agree: float = 0.6         # fraction of kept patches that agree on the BPM (+-6)
    # --- patches / frame rejection (used by face.py) ---
    patch_radius: float = 0.07     # patch radius as a fraction of face width
    min_patch_px: int = 80
    use_skin_mask: bool = True
    min_skin_frac: float = 0.6     # drop a patch in a frame if less than this fraction is skin-coloured
    skin_tol: float = 12.0         # a pixel is skin if its Cr/Cb are within this of the person's own skin colour
    luma_frac: float = 0.65        # ...and at least this fraction as bright as their typical skin (drops dark hair)
    max_frame_motion: float = 0.03       # face-widths moved in ONE frame
    max_brightness_jump: float = 0.05    # frame-to-frame change (a real pulse is only ~0.5%)
    # --- video-level report ---
    min_usable_frac: float = 0.3
    min_usable_windows: int = 3
    strong_frac: float = 0.5


@dataclass
class Window:
    t_end: float
    bpm: float | None
    snr_db: float
    agree: float                   # fraction of kept patches whose own peak is within +-6 BPM of the final
    coh: float                     # coherence between kept patches at the pulse frequency
    motion: float                  # face-widths / second
    fps: float
    n_patches: int
    usable: bool                   # could a pulse have been seen? (low motion, fps ok, enough patches)
    evidence: str                  # strong / weak / none
    reliable: bool                 # usable AND strong
    reasons: list = field(default_factory=list)
    patch_bpm: dict = field(default_factory=dict)   # name -> (bpm, snr_db) for every usable patch
    kept: list = field(default_factory=list)        # patches used for the final estimate
    freqs: np.ndarray | None = None
    power: np.ndarray | None = None
    waveform: np.ndarray | None = None


def analyze_window(t, rgb, motion, cfg: Config, names):
    """t: (T,) seconds. rgb: (T,P,3) mean colour per patch (NaN = missing). motion: (T,) face-widths moved
    since the previous frame. Returns a Window, or None while there isn't enough data yet."""
    if len(t) < 10 or (t[-1] - t[0]) < 0.8 * cfg.window_s:
        return None

    speed = motion[1:] / np.maximum(np.diff(t), 1e-3)
    speed = speed[~np.isnan(speed)]
    motion_score = float(np.percentile(speed, 80)) if len(speed) else float("inf")
    fps = float((len(t) - 1) / (t[-1] - t[0]))

    sigs, specs, snrs, peaks, used = [], [], [], [], []
    f = None
    for p in range(rgb.shape[1]):
        ok = ~np.isnan(rgb[:, p, :]).any(axis=1)
        if ok.mean() < cfg.min_valid_frac:
            continue
        tu, xu = dsp.resample(t, rgb[:, p, :])
        if tu is None:
            continue
        sig = dsp.pulse_signal(xu, dsp.FS, cfg.method)
        f, pw = dsp.spectrum(sig, dsp.FS)
        f0, snr = dsp.peak_snr(f, pw)
        sigs.append(sig); specs.append(pw / (pw.sum() + 1e-12))
        snrs.append(snr); peaks.append(f0); used.append(names[p])

    # Diagnostic information when insufficient patches are available (added by Arv)
    if len(sigs) < cfg.min_patches:
        valid = {names[p]: round(float((~np.isnan(rgb[:, p, :]).any(axis=1)).mean()), 2) for p in range(rgb.shape[1])}
        why = "no skin found" if not sigs else "too few skin patches"
        return Window(float(t[-1]), None, -99.0, 0.0, float("nan"), motion_score, fps, len(sigs),
                      False, "none", False,
                      [why, f"valid-frame fraction per patch: {valid}", f"need {cfg.min_patches} patches",
                       f"motion {motion_score:.4f}", f"fps {fps:.1f}"])

    keep = sorted(int(i) for i in np.argsort(snrs)[::-1][:cfg.top_k])
    p_avg = np.mean([specs[i] for i in keep], axis=0)    # average spectra: phase differences don't matter
    f0, snr = dsp.peak_snr(f, p_avg)
    agree = float(np.mean([abs(peaks[i] - f0) <= 0.1 for i in keep]))
    coh = dsp.coherence_at([sigs[i] for i in keep], dsp.FS, f0)

    reasons = []
    if motion_score > cfg.max_motion:
        reasons.append("too much motion")
    if fps < cfg.min_fps:
        reasons.append("low frame rate")
    usable = not reasons
    if snr < cfg.min_snr_db:
        reasons.append("weak pulse (low SNR)")
    if agree < cfg.min_agree:
        reasons.append("patches disagree")

    if snr >= cfg.min_snr_db and agree >= cfg.min_agree:
        evidence = "strong"
    elif snr >= cfg.weak_snr_db:
        evidence = "weak"
    else:
        evidence = "none"

    best = keep[int(np.argmax([snrs[i] for i in keep]))]
    return Window(
        t_end=float(t[-1]), bpm=float(60 * f0), snr_db=float(snr), agree=agree, coh=coh,
        motion=motion_score, fps=fps, n_patches=len(sigs), usable=usable, evidence=evidence,
        reliable=usable and evidence == "strong", reasons=reasons,
        patch_bpm={n: (float(60 * pk), float(sn)) for n, pk, sn in zip(used, peaks, snrs)},
        kept=[used[i] for i in keep], freqs=f, power=p_avg, waveform=sigs[best])


# ---------------------------------------------------------------------------------------------
# video-level report
# ---------------------------------------------------------------------------------------------
READINGS = {
    "strong": "Pulse-like signal found and shared by the skin patches. Typical of real video, but NOT proof "
              "(a good fake can also pass).",
    "weak": "Some pulse-like signal, but weak or unclear. Not enough to say anything.",
    "none": "No pulse found although the face was observable. Suspicious, but real clips with compression "
            "or poor light do this too.",
    "inconclusive": "Too little usable footage (motion, lost face or low fps). Cannot judge.",
}


def report(windows, cfg: Config | None = None):
    """Honest per-video summary. Evidence is judged ONLY over usable windows; with too few of them the
    answer is 'inconclusive', never 'fake'."""
    cfg = cfg or Config()
    n = len(windows)
    use = [w for w in windows if w.usable]
    out = {"n_windows": n, "n_usable": len(use), "frac_usable": len(use) / n if n else 0.0}
    if n == 0 or len(use) < cfg.min_usable_windows or out["frac_usable"] < cfg.min_usable_frac:
        out["pulse_evidence"] = "inconclusive"
    else:
        fr = {k: float(np.mean([w.evidence == k for w in use])) for k in ("strong", "weak", "none")}
        out.update(frac_strong=fr["strong"], frac_weak=fr["weak"], frac_none=fr["none"],
                   median_snr_db=float(np.median([w.snr_db for w in use])),
                   median_agree=float(np.median([w.agree for w in use])),
                   median_coh=float(np.nanmedian([w.coh for w in use])))
        if fr["strong"] >= cfg.strong_frac:
            out["pulse_evidence"] = "strong"
        elif fr["strong"] + fr["weak"] >= cfg.strong_frac:
            out["pulse_evidence"] = "weak"
        else:
            out["pulse_evidence"] = "none"
    out["reading"] = READINGS[out["pulse_evidence"]]
    return out


def format_window(w: Window):
    tag = "OK " if w.reliable else "-- "
    bpm = f"{w.bpm:5.1f}" if w.bpm else "  n/a"
    patches = " ".join(f"{'*' if n in w.kept else ' '}{n}={b:.0f}/{s:.0f}" for n, (b, s) in w.patch_bpm.items())
    return (f"{tag} t={w.t_end:6.1f}s bpm={bpm} snr={w.snr_db:5.1f}dB agree={w.agree:.2f} coh={w.coh:.2f} "
            f"motion={w.motion:.2f} fps={w.fps:.0f} evidence={w.evidence} usable={'Y' if w.usable else 'N'}"
            f" | {patches}  {', '.join(w.reasons)}")


def print_report(windows, cfg: Config | None = None):
    r = report(windows, cfg)
    print("\n=== PulseProof report (NOT a deepfake verdict) ===")
    print(f"usable windows : {r['n_usable']}/{r['n_windows']} ({100 * r['frac_usable']:.0f}%)")
    print(f"pulse evidence : {r['pulse_evidence'].upper()}")
    if "frac_strong" in r:
        print(f"  among usable windows: strong {r['frac_strong']:.0%}, weak {r['frac_weak']:.0%}, "
              f"none {r['frac_none']:.0%}")
        print(f"  median SNR {r['median_snr_db']:.1f} dB, agree {r['median_agree']:.2f}, coherence {r['median_coh']:.2f}")
    print(f"  {r['reading']}")
    print("  (thresholds are uncalibrated guesses until tuned on labelled real/fake data)")
    return r
