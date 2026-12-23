# PulseProof v2

PulseProof is a contactless remote photoplethysmography (rPPG) prototype that estimates heart rate from facial video and reports the quality of the pulse evidence.

It is **not a deepfake detector**. It evaluates pulse-like signals and indicates when the available evidence is insufficient. A real/fake classification system would require a separately trained and evaluated classifier.

## Features

- Face landmark detection using MediaPipe.
- Extraction of 11 small facial skin patches.
- Adaptive skin-colour filtering and frame rejection.
- POS and Green rPPG signal extraction methods.
- Signal detrending and band-pass filtering.
- Frequency-domain heart-rate estimation.
- Adaptive selection of the three strongest patches.
- Signal quality metrics: SNR, patch agreement, coherence, motion and FPS.
- Window-level reliability and evidence reporting.

## Installation

```bash
python -m pip install -r requirements.txt
```

Run the synthetic tests:

```bash
python selftest.py
```

The self-test uses synthetic signals and does not require a camera or dataset.

The MediaPipe face-landmark model is included at:

```text
pulseproof/face_landmarker.task
```

## Usage

Analyse a video:

```bash
python -m pulseproof video path/to/video.mp4
```

Analyse using the Green method:

```bash
python -m pulseproof video path/to/video.mp4 --method green
```

Save an annotated video:

```bash
python -m pulseproof video path/to/video.mp4 --debug-out overlay.mp4
```

Display plots:

```bash
python -m pulseproof video path/to/video.mp4 --plot
```

Run with a webcam:

```bash
python -m pulseproof webcam
```

### Options

| Option | Description |
|---|---|
| `--method pos` | Use POS (default) |
| `--method green` | Use the Green method |
| `--window 10` | Set analysis window length in seconds |
| `--no-skin-mask` | Disable skin-colour filtering |
| `--plot` | Display plots for video analysis |
| `--debug-out` | Save an annotated output video |

## Architecture

The project is organised into the following modules:

### 1. Face extraction — `face.py`

- Detects facial landmarks using MediaPipe.
- Identifies 11 facial regions suitable for skin-signal extraction.
- Extracts mean RGB values from each patch.
- Uses skin-colour filtering to reduce contamination from hair, facial hair and other non-skin regions.
- Rejects frames with excessive motion or sudden brightness changes.

### 2. Signal processing — `dsp.py`

- Converts patch RGB traces into pulse-related signals.
- Supports POS and Green methods.
- Resamples signals to a uniform sampling frequency.
- Applies detrending and a Butterworth band-pass filter between 0.7 and 4 Hz.
- Calculates power spectra and signal-to-noise ratio.

The frequency band corresponds approximately to 42–240 BPM.

### 3. Heart-rate estimation — `estimator.py`

- Analyses video using overlapping time windows.
- Calculates individual patch spectra.
- Selects the three patches with the strongest signal quality.
- Combines their spectra to estimate heart rate.
- Calculates patch agreement, coherence, motion and FPS.
- Determines whether each window is usable and whether its pulse evidence is strong, weak or absent.

### 4. Application pipeline — `app.py`

Connects face extraction, signal processing and estimation.

Supports video analysis, webcam analysis, annotated output and plotting.

### 5. Command-line interface — `__main__.py`

Provides the `video` and `webcam` commands and exposes the main configuration options.

## Evidence interpretation

PulseProof assigns evidence labels to individual windows:

- **Strong:** SNR ≥ 2 dB and patch agreement ≥ 0.6.
- **Weak:** Does not meet the strong criteria but SNR ≥ -2 dB.
- **None:** SNR < -2 dB.

A window is considered reliable only when it is usable and has strong evidence.

The final video-level report considers usable windows and can return an inconclusive result when there is insufficient usable data.

These thresholds are heuristic and are not clinically validated.

## Evaluation

PulseProof was evaluated on the UBFC-rPPG dataset containing 42 videos.

The evaluation script compares estimated heart rates against the reference heart-rate measurements in each video's `ground_truth.txt`.

Run:

```bash
python eval_ubfc.py path/to/DATASET_2 --method pos
```

For Green:

```bash
python eval_ubfc.py path/to/DATASET_2 --method green
```

### Benchmark results

| Metric | POS | Green |
|---|---:|---:|
| Videos | 42 | 42 |
| Evaluation windows | 2,438 | 2,438 |
| Reliable windows | 1,869 | 1,350 |
| Reliable coverage | 76.7% | 55.4% |
| MAE — all windows | 7.4 BPM | 12.9 BPM |
| Within ±5 BPM | 74% | 64% |
| MAE — reliable windows | 6.6 BPM | 6.7 BPM |

**Observations:**

- POS achieved lower overall MAE than Green.
- POS produced a higher proportion of reliable windows.
- Both methods achieved similar MAE when considering only reliable windows.
- POS is therefore used as the default method.

The reported MAE is calculated across pooled evaluation windows. Reliable-only MAE excludes windows that PulseProof did not classify as reliable. These metrics should be interpreted alongside reliable-window coverage.

This evaluation demonstrates prototype performance on UBFC-rPPG; it does not establish generalisation to unseen datasets or real-world conditions.

## Limitations

- Motion, compression and poor lighting can significantly degrade rPPG signals.
- Sudden illumination changes and periodic interference can produce misleading peaks.
- Skin-colour filtering and evidence thresholds are heuristic.
- Frequency resolution is limited by the analysis-window duration.
- A strong periodic disturbance can be mistaken for a pulse.
- Pulse estimation alone cannot establish whether a video is real or manipulated.

## Future work

Potential extensions include:

1. Evaluation on an independent rPPG dataset.
2. More robust motion and illumination compensation.
3. Improved patch-quality assessment.
4. Collection of labelled real and manipulated video samples.
5. Feature extraction and training of a separate real/fake classifier.
6. Subject-independent evaluation using group-based data splits.