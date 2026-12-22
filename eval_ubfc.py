"""
eval_ubfc.py - how many BPM off is the pulse reader on UBFC-rPPG (videos with a pulse oximeter recorded alongside)?

  python eval_ubfc.py path/to/UBFC_DATASET [--method pos|green] [--window 10]

Looks for every  <subject>/vid.avi  with a  ground_truth.txt  next to it. ground_truth.txt has three lines:
the PPG waveform, the heart rate (BPM), and the timestamps (seconds). Each of our windows is compared with the
average true heart rate over the same time span.
"""
import argparse
from pathlib import Path

import numpy as np

from pulseproof.app import run_video
from pulseproof.estimator import Config


def load_ground_truth(path):
    lines = [ln for ln in Path(path).read_text().splitlines() if ln.strip()]
    if len(lines) < 3:
        raise ValueError(f"{path}: expected 3 lines (PPG, heart rate, time), found {len(lines)}")
    return np.array(lines[2].split(), float), np.array(lines[1].split(), float)    # (time, heart rate)


def compare(windows, gt_t, gt_hr, window_s):
    """Rows of (t_end, estimated_bpm, true_bpm, reliable) for every window that has ground truth."""
    rows = []
    for w in windows:
        m = (gt_t >= w.t_end - window_s) & (gt_t <= w.t_end)
        if w.bpm is not None and m.any():
            rows.append((w.t_end, w.bpm, float(np.mean(gt_hr[m])), float(w.reliable)))
    return np.array(rows).reshape(-1, 4)


def summarize(rows):
    if len(rows) == 0:
        return {}
    err = np.abs(rows[:, 1] - rows[:, 2])
    rel = rows[:, 3] > 0
    return {"windows": len(rows), "reliable": int(rel.sum()),
            "mae_all": float(err.mean()), "within5_all": float((err <= 5).mean()),
            "mae_reliable": float(err[rel].mean()) if rel.any() else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--method", choices=["pos", "green"], default="pos")
    ap.add_argument("--window", type=float, default=10.0)
    a = ap.parse_args()
    cfg = Config(method=a.method, window_s=a.window)
    videos = sorted(Path(a.root).rglob("vid.avi"))
    if not videos:
        raise SystemExit(f"no vid.avi found under {a.root}")
    all_rows = []
    for v in videos:
        gt = v.with_name("ground_truth.txt")
        if not gt.exists():
            print(f"{v.parent.name}: no ground_truth.txt, skipped"); continue
        gt_t, gt_hr = load_ground_truth(gt)
        rows = compare(run_video(v, cfg, verbose=False), gt_t, gt_hr, a.window)
        s = summarize(rows)
        if s:
            all_rows.append(rows)
            mr = f"{s['mae_reliable']:.1f}" if s["mae_reliable"] is not None else "n/a"
            print(f"{v.parent.name:12s} windows={s['windows']:3d} reliable={s['reliable']:3d} "
                  f"MAE(all)={s['mae_all']:5.1f} BPM  within5={s['within5_all']:.0%}  MAE(reliable)={mr}")
    if all_rows:
        s = summarize(np.vstack(all_rows))
        mr = f"{s['mae_reliable']:.1f}" if s["mae_reliable"] is not None else "n/a"
        print(f"\nOVERALL ({len(all_rows)} videos): MAE(all)={s['mae_all']:.1f} BPM, within 5 BPM={s['within5_all']:.0%}, "
              f"MAE(reliable only)={mr} over {s['reliable']}/{s['windows']} windows")


if __name__ == "__main__":
    main()
