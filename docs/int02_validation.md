# INT-02: real PKLot validation and testing guide

INT-02 builds on INT-01's shared predictor. It checks file loading, coordinate
alignment, inference, occupancy classification, and saved visualizations on real
PKLot pairs. The current model is an initial baseline; model improvements remain
independent as long as `predict(image)` returns boxes in original image coordinates.

## Run the checks

Run all commands from the repository root in PowerShell, using the existing
Python 3.13 environment. Install requirements if this is a fresh checkout:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
```

Keep the original dataset under `data/raw/PKLot/` with its camera/weather/date
structure. For another location, supply `--dataset-root` to validation commands.
The first real-model run downloads the official pretrained `yolo11n.pt` weights
into `models/` if absent. Weights, dataset images, and `outputs/` remain local.

Validate the fixed 20-image INT-02 sample:

```powershell
.\.venv\Scripts\python.exe -m scripts.validate_subset --manifest configs/int02_sample_manifest.csv --dataset-root data/raw/PKLot --limit 0 --model models/yolo11n.pt --conf 0.25 --imgsz 640 --device cpu --threshold 0.15 --output-dir outputs/int02_review
Start-Process .\outputs\int02_review\review.html
```

The sample is selected evenly across the 106 sorted training image paths, from
09:20 to 18:05 on April 13, 2013. To regenerate a 20-pair selection from the full
manifest, omit `--manifest` and use `--limit 20` instead. `--limit 0` processes all
pairs in the requested split. The default split is `train`; INT-02 accepts only
`train` or `validation` so the final test set remains untouched.

The local review interface opens directly in a browser and needs no server or
extra Python packages. Choose an image, use Previous/Next or arrow keys, and
switch between original, geometry, prediction, reference, or side-by-side views.
Click an image to open its full resolution. The Show filter isolates
disagreements, processing errors, or unknown reference labels. Diagnostic details
list false occupied IDs, missed occupied IDs, boxes, and missing labels.

Red/green mean occupied/free in their respective views. Prediction is calculated
from image detections and geometry; the ground-truth view explicitly shows XML
labels. A difference between them is an algorithm diagnostic, not necessarily an
integration failure. Inspect alignment in Geometry only before judging detection.

The report folder contains:

- `review.html` and `images/`: portable visual review; keep them together.
- `report.json`: configuration, environment, hashes, per-image predictions and diagnostics.
- `checks.csv`: image processing status, counts, timing, and disagreement IDs.
- `selected_manifest.csv`: the exact processed pairs, relative to `--dataset-root`.

A run exits with code 1 if any pair fails, after exporting a report for inspection.
Prediction disagreements alone do not fail integration. Timing includes detection
and occupancy classification; model loading is recorded separately. The first
prediction includes cold-start overhead.

Validate the entire training subset:

```powershell
.\.venv\Scripts\python.exe -m scripts.validate_subset --limit 0 --output-dir outputs/int02_train_all
Start-Process .\outputs\int02_train_all\review.html
```

Reproduce the representative difficult image through the single-image CLI:

```powershell
.\.venv\Scripts\python.exe main.py --image data/raw/PKLot/UFPR05/Cloudy/2013-04-13/2013-04-13_13_55_08.jpg --xml data/raw/PKLot/UFPR05/Cloudy/2013-04-13/2013-04-13_13_55_08.xml --model models/yolo11n.pt --conf 0.25 --threshold 0.15 --output outputs/int02_case_1355.png
Start-Process .\outputs\int02_case_1355.png
```

To inspect a colleague's improved model on the same pairs, rerun the sample
command with `--model models/<new-weights>.pt` and a different `--output-dir`.
Keep the manifest, confidence, image size, and occupancy threshold fixed when
isolating the model's effect. Use validation, not test, for parameter selection.
This HTML interface reviews generated runs. For interactive image/XML/model
selection, editable parameters, background inference, and saving results, use
the [desktop test bench](gui.md): `python gui.py`.

## Recorded real run — December 4, 2026

Configuration: `yolo11n.pt`, COCO vehicle classes `[2, 3, 5, 7]`, `conf=0.25`,
`imgsz=640`, CPU, overlap threshold `0.15`. Original resolution is 1280×720.

Environment: Python 3.13.9, PyTorch 2.14.1+cpu, Ultralytics 8.4.184,
OpenCV 4.14.0, Windows 11.

| Check | Fixed sample | Entire training subset |
|---|---:|---:|
| Images processed successfully | 20/20 | 106/106 |
| Processing errors | 0 | 0 |
| Images with at least one disagreement | 18 | 95 |
| False occupied predictions | 22 | 125 |
| Missed occupied labels | 5 | 29 |
| Unknown labels, excluded from comparison | 0 | 9 |

The nine unknown labels are spots `8`, `9`, and `10` in the 11:20, 11:25, and
11:30 images. Geometry still produces predictions for these spots; missing
reference values do not become false FREE labels.

The 20-image sample contains 800 labeled spot observations. The full training
run has 4,231 valid labeled observations and nine unknown ones. These observations
are correlated frames from one camera, one weather condition, and one day, so
they do not establish generalization or final model quality. Validation and test
splits were not used for these runs. Dataset metrics and parameter selection
remain EVAL-01/EVAL-02.

The full training run's mean prediction time was 79.06 ms and median was 51.79 ms,
including a cold first prediction. These are local observations, not a hardware
independent performance guarantee. Exact configuration and timing are in the
generated JSON files.

Weights SHA-256:
`0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`.

Source manifest SHA-256:
`adf479f52439121413075e8bb42677e929fa8d7ed2cff0da4b89a0baf0c7f475`.

## Reproducible findings for follow-up issues

### AI: visible occupied spot receives no vehicle box

Input: `2013-04-13_13_55_08.jpg`, UFPR05/Cloudy. Spot `1` contains a visible
dark car, but the baseline returns no box over it. Prediction is FREE while
the XML label is OCCUPIED. The same image's spot `1` is listed under missed
occupied IDs in the report. Investigate this in the separate detector work.

### CV: a vehicle box covers adjacent empty spaces

On the same image, spots `6`, `8`, and `37` become OCCUPIED while their XML
labels are FREE. Visual inspection shows neighboring vehicle boxes covering
part of these empty polygons. The overall image has 15 boxes, 17 predicted
occupied spots, and 15 occupied reference labels. This demonstrates that vehicle
counts alone cannot measure occupancy quality.

Candidate experiments for EVAL-02: compare the existing center rule with overlap,
calibrate coverage thresholds on validation, and assess one-to-one vehicle/spot
association or instance masks. Keep the current baseline until the evaluator
can measure a proposed change fairly.

### Review usability: dense prediction labels overlap

The original prediction renderer writes full `ID: FREE/OCCUPIED` strings at
polygon vertices. At the distant top rows these can overlap. A follow-up can
use compact centered IDs, a color legend, optional boxes, and a selected-spot
detail panel. The current review includes a geometry-only view with centered IDs
and full-resolution links to help inspect these cases.

These are local issue drafts with reproduction steps, ready to transfer to the
repository tracker. No critical coordinate or file-integration failure was found
on the 106-image training run.

## Next steps

1. EVAL-01: an occupancy evaluator with aggregated metrics and camera/weather/split reports.
2. EVAL-02: baseline versus center, parameter selection on validation, final fixed test run.
3. Broader PKLot data: more capture days, cameras, and weather conditions.
4. Optional desktop UI extensions: compare saved model runs and inspect individual
   selected spots. Image/XML/model selection and background inference are already
   available in the [desktop test bench](gui.md).
