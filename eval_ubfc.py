"""
eval_ubfc.py - how many BPM off is the pulse reader on UBFC-rPPG (videos with a pulse oximeter recorded alongside)?

  python eval_ubfc.py path/to/UBFC_DATASET [--method pos|green] [--window 10] [--limit 5]
  python eval_ubfc.py path/to/UBFC_DATASET --compare        # pos AND green from ONE pass (half the time)
  python eval_ubfc.py path/to/UBFC_DATASET --only subject11 --detail --csv s11.csv   # look inside one subject

Looks for every  <subject>/vid.avi  with a  ground_truth.txt  next to it. ground_truth.txt has three lines:
the PPG waveform, the heart rate (BPM), and the timestamps (seconds). Each of our windows is compared with the
average true heart rate over the same time span.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from pulseproof.app import run_video, run_video_methods
from pulseproof.estimator import Config


def load_ground_truth(path):
    lines = [ln for ln in Path(path).read_text().splitlines() if ln.strip()]
    if len(lines) < 3:
        raise ValueError(f"{path}: expected 3 lines (PPG, heart rate, time), found {len(lines)}")
    return np.array(lines[2].split(), float), np.array(lines[1].split(), float)    # (time, heart rate)


def gt_in_window(gt_t, gt_hr, t_end, window_s):
    """True heart rate over a window. MEDIAN, not mean: pulse-oximeter glitches (zeros, spikes) must not
    drag the reference around."""
    m = (gt_t >= t_end - window_s) & (gt_t <= t_end)
    return float(np.median(gt_hr[m])) if m.any() else None


def table(windows, gt_t, gt_hr, window_s):
    """One dict per window that has ground truth, with everything needed to understand a failure."""
    out = []
    for w in windows:
        gt = gt_in_window(gt_t, gt_hr, w.t_end, window_s)
        if w.bpm is None or gt is None:
            continue
        out.append(dict(t_end=w.t_end, est=w.bpm, gt=gt, err=w.bpm - gt, snr=w.snr_db, agree=w.agree,
                        coh=w.coh, motion=w.motion, fps=w.fps, evidence=w.evidence, usable=w.usable,
                        reliable=w.reliable, kept="+".join(w.kept)))
    return out


def compare(windows, gt_t, gt_hr, window_s):
    """Rows of (t_end, estimated_bpm, true_bpm, reliable) for every window that has ground truth."""
    rows = []
    for w in windows:
        gt = gt_in_window(gt_t, gt_hr, w.t_end, window_s)
        if w.bpm is not None and gt is not None:
            rows.append((w.t_end, w.bpm, gt, float(w.reliable)))
    return np.array(rows).reshape(-1, 4)


def summarize(rows):
    if len(rows) == 0:
        return {}
    err = np.abs(rows[:, 1] - rows[:, 2])
    rel = rows[:, 3] > 0
    return {"windows": len(rows), "reliable": int(rel.sum()),
            "mae_all": float(err.mean()), "within5_all": float((err <= 5).mean()),
            "mae_reliable": float(err[rel].mean()) if rel.any() else None}


def fmt(s):
    mr = f"{s['mae_reliable']:.1f}" if s["mae_reliable"] is not None else "n/a"
    return (f"windows={s['windows']:3d} reliable={s['reliable']:3d} MAE(all)={s['mae_all']:5.1f} BPM "
            f"within5={s['within5_all']:.0%} MAE(reliable)={mr}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--method", choices=["pos", "green"], default="pos")
    ap.add_argument("--compare", action="store_true", help="run pos and green together from one pass")
    ap.add_argument("--window", type=float, default=10.0)
    ap.add_argument("--limit", type=int, help="only use the first N subjects")
    ap.add_argument("--only", help="only subjects whose folder name contains this text, e.g. subject11")
    ap.add_argument("--detail", action="store_true", help="print every window: estimate vs truth, SNR, motion...")
    ap.add_argument("--csv", help="write every window of every subject to this CSV file")
    a = ap.parse_args()
    cfg = Config(method=a.method, window_s=a.window)
    methods = ("pos", "green") if a.compare else (a.method,)
    videos = sorted(Path(a.root).rglob("vid.avi"))
    if not videos:
        raise SystemExit(f"no vid.avi found under {a.root}")
    if a.only:
        videos = [v for v in videos if a.only in v.parent.name]
    if a.limit:
        videos = videos[:a.limit]
    print(f"{len(videos)} video(s), methods: {', '.join(methods)}")
    all_rows = {m: [] for m in methods}
    csv_rows = []
    for v in videos:
        gt = v.with_name("ground_truth.txt")
        if not gt.exists():
            print(f"{v.parent.name}: no ground_truth.txt, skipped"); continue
        gt_t, gt_hr = load_ground_truth(gt)
        bad = int(((gt_hr < 40) | (gt_hr > 180)).sum())
        print(f"{v.parent.name}: true HR median {np.median(gt_hr):.0f} BPM (range {gt_hr.min():.0f}-{gt_hr.max():.0f})"
              + (f"  WARNING: {bad} ground-truth samples outside 40-180 BPM (sensor glitches?)" if bad else ""))
        results = run_video_methods(v, cfg, methods)
        for m in methods:
            tab = table(results[m], gt_t, gt_hr, a.window)
            csv_rows += [dict(subject=v.parent.name, method=m, **r) for r in tab]
            if a.detail:
                print(f"  --- {v.parent.name} / {m}:  t_end   est    true    err   snr agree motion rel  patches kept")
                for r in tab:
                    print(f"      {r['t_end']:6.1f} {r['est']:6.1f} {r['gt']:6.1f} {r['err']:6.1f} {r['snr']:5.1f} "
                          f"{r['agree']:5.2f} {r['motion']:6.2f}  {'Y' if r['reliable'] else '-'}   {r['kept']}")
            rows = compare(results[m], gt_t, gt_hr, a.window)
            s = summarize(rows)
            if s:
                all_rows[m].append(rows)
                print(f"{v.parent.name:12s} {m:5s} {fmt(s)}")
    print()
    if a.csv and csv_rows:
        with open(a.csv, "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(csv_rows[0])); wr.writeheader(); wr.writerows(csv_rows)
        print(f"wrote {len(csv_rows)} windows to {a.csv}")
    for m in methods:
        if all_rows[m]:
            s = summarize(np.vstack(all_rows[m]))
            print(f"OVERALL {m:5s} ({len(all_rows[m])} videos): {fmt(s)}")


if __name__ == "__main__":
    main()
