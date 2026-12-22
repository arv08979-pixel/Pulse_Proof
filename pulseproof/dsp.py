"""
dsp.py - signal-processing building blocks.
No video and no faces in here: just numbers in, numbers out, so every function can be tested alone.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, coherence, detrend, periodogram, sosfiltfilt

BAND_HZ = (0.7, 4.0)   # 42-240 beats per minute (beats/min = Hz x 60)
FS = 30.0              # every window is resampled to this rate before processing


def resample(t, x, fs=FS):
    """Put irregular, gappy samples on a uniform time grid.
    t: (T,) seconds. x: (T,) or (T,C) with NaN = missing. Returns (tu, xu) with xu shaped (N,C),
    or (None, None) if there are too few valid samples."""
    x = np.asarray(x, float)
    if x.ndim == 1:
        x = x[:, None]
    ok = ~np.isnan(x).any(axis=1)
    if ok.sum() < 2:
        return None, None
    tu = np.arange(t[0], t[-1], 1.0 / fs)
    xu = np.stack([np.interp(tu, t[ok], x[ok, c]) for c in range(x.shape[1])], axis=1)
    return tu, xu


def bandpass(x, fs=FS, band=BAND_HZ, order=4):
    """Keep only frequencies where a heartbeat can live (zero-phase Butterworth)."""
    sos = butter(order, band, btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x)


def green_signal(rgb):
    """Simplest rPPG: the green channel divided by its own mean (so patch brightness doesn't matter)."""
    g = rgb[:, 1]
    return g / (g.mean() + 1e-9) - 1.0


def pos_signal(rgb, fs=FS, win_s=1.6):
    """POS (Wang et al. 2017). Projects colour-normalised RGB onto a plane that cancels most motion and
    lighting changes. rgb: (T,3) mean colour per frame -> (T,) pulse signal."""
    T = len(rgb)
    l = max(int(round(win_s * fs)), 8)
    P = np.array([[0.0, 1.0, -1.0], [-2.0, 1.0, 1.0]])
    out = np.zeros(T)
    for n in range(l, T + 1):
        seg = rgb[n - l:n].T                                   # 3 x l
        cn = seg / (seg.mean(axis=1, keepdims=True) + 1e-9)    # normalise each colour by its mean
        s = P @ cn
        h = s[0] + (s[0].std() / (s[1].std() + 1e-9)) * s[1]
        out[n - l:n] += h - h.mean()                           # overlap-add
    return out


def pulse_signal(rgb, fs=FS, method="pos"):
    """(T,3) colour trace -> detrended, band-passed pulse signal."""
    raw = pos_signal(rgb, fs) if method == "pos" else green_signal(rgb)
    return bandpass(detrend(raw), fs)


def spectrum(x, fs=FS, nfft=4096):
    """Power spectrum restricted to the heart-rate band. Zero-padding only interpolates; the true
    frequency resolution is 1/window_length (10 s -> 0.1 Hz = 6 BPM)."""
    f, p = periodogram(x, fs=fs, window="hann", nfft=nfft, detrend=False)
    m = (f >= BAND_HZ[0]) & (f <= BAND_HZ[1])
    return f[m], p[m]


def peak_snr(f, p, half_width=0.15):
    """Strongest frequency, and SNR in dB: power near the peak (and its 2nd harmonic) vs the rest of the band."""
    f0 = f[np.argmax(p)]
    near = (np.abs(f - f0) <= half_width) | (np.abs(f - 2 * f0) <= half_width)
    sig, noise = p[near].sum(), p[~near].sum()
    return f0, 10 * np.log10((sig + 1e-12) / (noise + 1e-12))


def coherence_at(signals, fs, f0, nperseg=128):
    """Mean magnitude-squared coherence between every pair of signals at frequency f0.
    A real pulse is shared by all skin patches, so this should be high. (Biased upward with few segments.)"""
    vals = []
    for i in range(len(signals)):
        for j in range(i + 1, len(signals)):
            f, c = coherence(signals[i], signals[j], fs=fs, nperseg=min(nperseg, len(signals[i])))
            vals.append(c[np.argmin(np.abs(f - f0))])
    return float(np.mean(vals)) if vals else float("nan")
