# PulseProof v2

Contactless pulse (rPPG) from face video, plus an honest "pulse evidence" report.
It is **not** a deepfake detector yet: it measures how much pulse-like signal a face video contains and says
when it cannot tell. A real/fake decision needs a classifier trained on labelled videos (see "Next").

## Install and check
```
python -m pip install -r requirements.txt
python selftest.py            # synthetic data only: no camera, no model download
```

## Use
```
python -m pulseproof video clip.mp4 --plot --debug-out overlay.mp4
python -m pulseproof webcam
python eval_ubfc.py path/to/UBFC_DATASET          # BPM error vs the pulse oximeter
```
Options: `--method pos|green` (POS is the default, green is the simplest version), `--window 10`
(seconds; use 8-10 for short dataset clips, 15-20 for your own long recordings), `--no-skin-mask`.
The first run downloads the MediaPipe face-landmark model (needs internet).

## How it works (the three stages from the yarPPG deep dive)
1. **Patches** (`face.py`): face landmarks -> 11 small skin discs (forehead, nose, cheeks, chin). A disc that is
   not mostly skin-coloured (hair, beard, glasses) is dropped for that frame. Frames with a head jump or a
   brightness step (auto-exposure, flicker) are rejected.
2. **Signal** (`dsp.py`): mean colour per patch -> POS (or green) -> detrend -> band-pass 0.7-4 Hz.
3. **Heart rate** (`estimator.py`): per 10 s window, power spectrum per patch, keep the best 3 patches (so the
   choice adapts to each person), average their spectra, strongest peak x 60 = BPM. Quality numbers:
   SNR, agreement between patches, coherence between patches, motion, fps.

Each window is **usable** (low motion, fps ok) or not, and its evidence is **strong / weak / none**.
The video report judges evidence only over usable windows, and says **INCONCLUSIVE** when there are too few.

## Read the terminal lines
`OK  t=12.0s bpm=72.1 snr=11.2dB agree=1.00 coh=0.9 motion=0.05 fps=30 evidence=strong usable=Y | *cheek_l=72/11 ...`
`*` marks the patches used for the estimate; `name=bpm/snr` is each patch on its own.

## Limits (be honest about these)
- Compression, motion and poor light weaken the pulse a lot. Many real videos show no clean pulse.
- Good face-swap deepfakes can copy the pulse of the source video, so a pulse alone is not proof of real.
- A strong periodic disturbance (e.g. 127 BPM lamp flicker) can beat the real pulse.
- Thresholds (2 dB, -2 dB, 0.3 face-widths/s, ...) are guesses until tuned on labelled data.
- Landmark indices for the patches are untested on a real face here: check the circles with `--debug-out`.

## Next
1. Run `eval_ubfc.py` on UBFC-rPPG. If the error is a few BPM, the pulse reader is validated.
2. Collect real and fake clips (same dataset, same compression), save per-video features
   (median SNR, agree, coherence, fraction strong), train a simple classifier, split by person (GroupKFold),
   test on a second dataset.
