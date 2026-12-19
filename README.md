
# Semantic Parking Detector

University project for **Image Processing and Computer Vision (IOC)**.

Detection of available and occupied parking spaces using the **PKLot dataset**, **Python**, **OpenCV**, and **Artificial Intelligence (YOLO)**.

The project uses a pretrained YOLO model for vehicle detection and computer vision algorithms to determine whether individual parking spaces are occupied.

The goal is to develop, improve, and evaluate parking occupancy detection algorithms using image processing and AI techniques.

> **Project status:** The detection pipeline, desktop GUI, visual review, dataset evaluation, and validation calibration are implemented. An expanded 216-image validation across three cameras and three weather conditions selected `yolo11n.pt`, `imgsz=1920`, `conf=0.15`, and the box-center occupancy rule (94.15% occupied-class F1 on validation). A 72-image, nine-day test measured 93.01% occupied-class F1 after a documented annotation-quality revision. See [evaluation results and limitations](docs/evaluation.md).

---

## 1. Technologies

The following technologies are used:

| Technology | Purpose |
|---|---|
| Python 3.13 | Main programming language |
| PyCharm | Development environment |
| OpenCV | Image processing and computer vision |
| Ultralytics YOLO | AI-based vehicle detection |
| PyTorch | Deep learning framework |
| NumPy | Numerical operations and image masks |
| pytest | Automated testing |
| Git & GitHub | Version control and collaboration |

A dedicated GPU is not required to run the initial application. However, an NVIDIA GPU is recommended for training or fine-tuning larger AI models.

---

## 2. Prerequisites

Before setting up the project, install:

- **Python 3.13**
- PyCharm (Community or Professional)
- Git
- An internet connection for downloading dependencies and pretrained models

The following instructions are intended for **Windows 10/11 using PowerShell**.

### Verify Python installation

Open PowerShell and run:

```powershell
py -3.13 --version
```

Expected output:

```text
Python 3.13.x
```

Verify Git:

```powershell
git --version
```

---

## 3. Clone the Repository

Open PyCharm and select:

**Get from VCS → Git**

Enter the repository URL:

```text
https://github.com/andrei-mandroc/Semantic-Parking-Detector.git
```

Choose a local directory and click **Clone**.

Alternatively, clone using the terminal:

```powershell
git clone https://github.com/andrei-mandroc/Semantic-Parking-Detector.git
cd Semantic-Parking-Detector
```

Open the cloned project in PyCharm.

All following commands must be executed from the project root directory, containing `main.py` and `requirements.txt`.

---

## 4. Python Virtual Environment

Each developer should use a separate Python virtual environment.

The recommended Python version is **3.13**.

### Create the virtual environment

From the project root, run:

```powershell
py -3.13 -m venv .venv
```

This creates a `.venv` directory containing the project's Python interpreter and installed packages.

### Configure PyCharm Interpreter

Navigate to:

**File → Settings → Python → Interpreter**

Depending on the PyCharm version, select:

**Add Interpreter → Add Local Interpreter → Existing**

Select the interpreter:

```text
<project-directory>\.venv\Scripts\python.exe
```

Apply the configuration.

> If PyCharm has already created a Python 3.13 virtual environment, reuse the existing environment instead of creating another one.

The `.venv` directory is excluded from Git using `.gitignore`.

---

## 5. Install Dependencies

Open the terminal in PyCharm.

### Upgrade pip

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

### Install required libraries

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The `requirements.txt` file contains:

```text
opencv-python>=4.10,<5
numpy>=1.26,<3
ultralytics>=8.3,<9
pytest>=8,<10
customtkinter>=5.2.2,<6
```

Ultralytics installs the required AI dependencies, including PyTorch.

### Verify installation

Run:

```powershell
.\.venv\Scripts\python.exe -c "import cv2, torch, ultralytics; print('Setup OK')"
```

Expected output:

```text
Setup OK
```

### GPU Support (Optional)

For NVIDIA GPU acceleration, install a compatible CUDA-enabled version of PyTorch.

Official installation instructions:

https://pytorch.org/get-started/locally/

GPU configuration is optional for the initial development stage.

---

## 6. Project Structure

```text
Semantic-Parking-Detector/
│
├── configs/
│   ├── parking_spaces.json
│   ├── pklot_manifest.csv
│   ├── eval_expanded_validation.csv
│   └── eval_expanded_final.csv
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── samples/
│
├── docs/
│
├── models/
│
├── outputs/
│
├── scripts/
│   ├── build_manifest.py
│   ├── build_holdout_manifest.py
│   ├── evaluate_dataset.py
│   ├── validate_subset.py
│   └── README.md
│
├── src/
│   ├── __init__.py
│   │
│   ├── data/
│   │   ├── manifest.py
│   │   └── pklot_parser.py
│   │
│   ├── detection/
│   │   ├── __init__.py
│   │   ├── yolo_detector.py
│   │   └── segmentation_detector.py
│   │
│   ├── evaluation/
│   │   ├── evaluator.py
│   │   └── metrics.py
│   │
│   ├── parking/
│   │   ├── __init__.py
│   │   └── occupancy.py
│   │
│   ├── gui.py
│   ├── gui_runner.py
│   ├── pipeline.py
│   └── visualization/
│       ├── __init__.py
│       ├── render.py
│       └── review.py
│
├── tests/
│   ├── test_occupancy.py
│   ├── test_pipeline.py
│   ├── test_evaluate_dataset.py
│   └── test_holdout_manifest.py
│
├── main.py
├── gui.py
├── requirements.txt
├── .gitignore
└── README.md
```

### Directory Responsibilities

| Directory | Description |
|---|---|
| `configs/` | Parking-space geometry and versioned dataset manifests |
| `data/raw/` | Original PKLot dataset |
| `data/processed/` | Preprocessed images and annotations |
| `data/samples/` | Sample images for local testing |
| `docs/` | GUI, validation, and evaluation guides |
| `models/` | Local pretrained or fine-tuned model weights |
| `outputs/` | Generated images and detection results |
| `scripts/` | Dataset preparation, validation, evaluation, and experiment commands |
| `src/data/` | Dataset loading and annotation parsing |
| `src/detection/` | YOLO vehicle detection and optional instance-segmentation experiment |
| `src/evaluation/` | Per-space metrics and dataset summaries |
| `src/parking/` | Parking occupancy classification algorithms |
| `src/visualization/` | Drawing detected vehicles and parking spaces |
| `tests/` | Automated tests |
| `main.py` | Application entry point |
| `gui.py`, `src/gui.py`, `src/gui_runner.py` | Desktop app, controls, inference runner, and export |
| `src/pipeline.py` | Shared prediction flow for CLI and GUI |

Empty directories are preserved in Git through `.gitkeep` files.
The tree lists the main files; `scripts/`, `src/`, and `tests/` contain additional
experiment, visualization, and test modules.

---

## 7. Running the Application

### Step 1: Add a test image

Place a parking lot image inside:

```text
data/samples/
```

For example:

```text
data/samples/parking.jpg
```

### Step 2: Run vehicle detection

Execute:

```powershell
.\.venv\Scripts\python.exe main.py --image data/samples/parking.jpg
```

The application will:

1. Load the input image using OpenCV.
2. Initialize the pretrained YOLO model.
3. Detect vehicles in the image.
4. Evaluate configured parking spaces, if available.
5. Draw the detection results.
6. Save the annotated image.

The first execution may automatically download the pretrained `yolo11n.pt` model.

### Step 3: View the results

The annotated image is saved in:

```text
outputs/parking_annotated.jpg
```

The terminal displays the number of detected vehicles and, if parking spaces are configured, their occupancy statistics.

### Optional Parameters

```powershell
.\.venv\Scripts\python.exe main.py --image data/samples/parking.jpg --model yolo11n.pt --config configs/parking_spaces.json --threshold 0.15
```

### Predict occupancy from PKLot XML (INT-01)

Use a matching image/XML pair from the local dataset:

```powershell
.\.venv\Scripts\python.exe main.py --image data/raw/PKLot/UFPR05/Cloudy/2013-04-14/2013-04-14_06_40_00.jpg --xml data/raw/PKLot/UFPR05/Cloudy/2013-04-14/2013-04-14_06_40_00.xml --model yolo11n.pt --conf 0.25 --threshold 0.15
```

The saved image shows predicted `FREE`/`OCCUPIED` labels, vehicle boxes, and parking
polygons. The terminal prints vehicle and occupied/free space counts. XML occupancy
labels are discarded by the geometry loader and never passed to prediction.

`--xml` and `--config` cannot be supplied together. With neither option, the app
uses `configs/parking_spaces.json` as before. Image and XML filenames must have
the same stem. All polygons and boxes use the original image coordinates;
out-of-bounds polygons are rejected. PKLot XML does not declare image dimensions,
so these checks cannot prove that a same-named XML belongs to the correct camera.

Available arguments:

| Argument | Description |
|---|---|
| `--image` | Input image path (required) |
| `--model` | YOLO model weights |
| `--xml` | Matching PKLot XML; geometry is used for prediction |
| `--config` | Manual parking-space JSON; mutually exclusive with `--xml` |
| `--conf` | YOLO confidence threshold in `(0, 1]` (default `0.25`) |
| `--imgsz` | YOLO inference size; omit for the model default |
| `--device` | YOLO device, for example `cpu` or `0` |
| `--method` | `overlap` (default) or `center` occupancy rule |
| `--threshold` | Minimum polygon coverage ratio for `overlap` (default `0.15`) |
| `--output` | Output image path; defaults to `outputs/<image>_annotated.jpg` |

The default occupancy threshold is `0.15` (15%); it is separate from YOLO's
confidence threshold. The output path must differ from the input image.

For the configuration selected by the three-camera validation, use a matching
image/XML pair with `--model models/yolo11n.pt --conf 0.15 --imgsz 1920
--device cpu --method center`. The `center` rule does not take `--threshold`.
The CLI default remains `overlap` for existing commands; the GUI defaults to
`center`. The selected model weights must be available locally.

> Without configured parking polygons, the application performs vehicle detection only.

### Inspect PKLot annotations

To visualize the parking-space polygons from a matching image and XML file without running YOLO:

```powershell
.\.venv\Scripts\python.exe -m scripts.visualize_annotations --image data/raw/PKLot/UFPR05/Cloudy/2013-04-14/2013-04-14_06_40_00.jpg --xml data/raw/PKLot/UFPR05/Cloudy/2013-04-14/2013-04-14_06_40_00.xml --mode geometry
```

Use `--mode ground-truth` to display the XML occupancy labels in green (free) and red (occupied). This view is for checking annotations and does not show AI predictions. Both modes save an image in `outputs/`.

### Real-image validation and visual review (INT-02)

```powershell
.\.venv\Scripts\python.exe -m scripts.validate_subset --manifest configs/int02_sample_manifest.csv --limit 0 --output-dir outputs/int02_review
Start-Process .\outputs\int02_review\review.html
```

This runs the shared predictor on a fixed 20-image training sample and exports
an interactive local HTML review, original/geometry/prediction/reference images,
JSON diagnostics, and CSV checks. The model loads once; image errors are reported
without losing the rest of the batch. The review works directly from disk.
Use `--limit 0` with the full default manifest to process the entire training
split; test is reserved for final evaluation. See the [step-by-step testing guide
and observed limitations](docs/int02_validation.md) for reproduction commands,
real-run results, model comparison, and proposed improvements.

### Desktop test bench

```powershell
.\.venv\Scripts\python.exe gui.py
```

Select an image, XML annotation, and local YOLO weights; configure confidence,
occupancy rule, inference size, and device; then click **Run prediction**.
The GUI starts with the expanded-validation winner: `conf=0.15`, `imgsz=1920`,
and the `center` rule. Select `overlap` to use the coverage threshold.
The desktop app runs inference in the background and provides original,
geometry, prediction, and reference tabs, preview zoom, a per-space comparison
table, and full-resolution prediction/JSON export. Rounded panels, threshold
sliders, and result cards make common testing actions available in one view.
The table starts collapsed; **Expand scene**, mouse-wheel zoom up to 400%, and
drag-to-pan make parking spots easier to inspect. Translucent occupancy colors
and centered IDs keep the overlay readable; vehicle boxes are optional.
The interface uses CustomTkinter; install the updated `requirements.txt` when
upgrading. A matching sibling XML is selected automatically when browsing an
image. See the [GUI guide](docs/gui.md)
for setup, model selection, controls, and testing.

---

## 8. Parking Space Configuration

Parking-space coordinates are stored in:

```text
configs/parking_spaces.json
```

Example:

```json
{
  "image_width": 1280,
  "image_height": 720,
  "spaces": [
    {
      "id": "A1",
      "polygon": [
        [50, 100],
        [150, 100],
        [160, 180],
        [40, 180]
      ]
    },
    {
      "id": "A2",
      "polygon": [
        [170, 100],
        [270, 100],
        [280, 180],
        [160, 180]
      ]
    }
  ]
}
```

Each parking space is represented by a polygon containing its image coordinates.

The coordinates in this example are illustrative and must be replaced with actual coordinates from the selected parking image.

Different camera views require different parking-space configurations.

### Occupancy Detection Algorithm

The initial occupancy algorithm works as follows:

1. Detect vehicles using YOLO.
2. Extract bounding boxes for detected vehicles.
3. Generate a binary mask for each parking-space polygon.
4. Calculate the intersection between each parking-space mask and the detected vehicle bounding boxes.
5. Calculate the coverage ratio.
6. Classify the parking space as free or occupied.

The coverage ratio is calculated using:

```text
coverage = overlapping_area / parking_space_area
```

The initial classification rule is:

```text
coverage >= threshold  → OCCUPIED
coverage < threshold   → FREE
```

This is an initial geometric heuristic and must be evaluated and improved using the PKLot dataset.

The `center` alternative marks a space occupied if the center of any detected
vehicle box falls inside its polygon. It does not use a coverage threshold.
The desktop GUI exposes both rules. The CLI defaults to `overlap` for existing
commands; use `--method center` to run the selected rule. The expanded-validation
score above applies only with its recorded model and detector settings, and is
not a final test result.

Run the expanded-validation configuration from the CLI with `--model models/yolo11n.pt
--conf 0.15 --imgsz 1920 --device cpu --method center`, plus the matching
`--image` and `--xml` arguments.

`classify_spaces` keeps the original polygon-overlap baseline with a configurable
threshold (default `0.15`). `coverage_scores` exposes each overlap ratio.
`classify_spaces_by_center` is a second rule that marks a space occupied when
the center of a vehicle box lies inside or on its polygon boundary. Both rules
use vehicle boxes and space geometry, never XML occupancy labels.

Large boxes and vehicles between spaces can produce incorrect associations.
Oblique views, occlusions, and vehicles missed by the detector can also cause
errors. The default threshold is a starting value, not a validated optimum.

`--xml` loads parking-space coordinates automatically from PKLot annotations.

### Shared prediction pipeline

`src/pipeline.py` keeps geometry loading and prediction reusable by the CLI and
the future dataset evaluator:

```python
from src.pipeline import load_parking_spaces, predict_occupancy

spaces = load_parking_spaces(image.shape[:2], xml_path=xml_path)
vehicles, statuses = predict_occupancy(image, spaces, detector, threshold=0.15)
```

The caller creates the detector once and can reuse it for multiple images.
It only needs `predict(image) -> list[tuple[int, int, int, int]]` in original
image coordinates, so model improvements can remain in `src/detection/`.
Rendering and evaluation stay outside prediction. An evaluator can obtain
`spaces, ground_truth` directly from `parse_annotation`, pass only `spaces`
to `predict_occupancy`, then compare `statuses` with `ground_truth` separately.

---

## 9. PKLot Dataset

The project uses the **PKLot dataset**, containing parking lot images captured under different environmental conditions.

The dataset provides annotations that can be used to identify individual parking spaces and their occupancy status.

### Planned Dataset Processing

The dataset processing component will:

1. Read parking lot images.
2. Parse XML annotation files.
3. Extract parking-space coordinates.
4. Extract ground-truth occupancy labels.
5. Generate parking-space masks.
6. Prepare data for AI training and evaluation.

Original dataset files should be stored in:

```text
data/raw/
```

Processed data should be stored in:

```text
data/processed/
```

Dataset files are excluded from Git because of their size.

### Build a PKLot manifest (CV-05)

Run from the project root after extracting images and matching XML files under
`data/raw/PKLot/`:

```powershell
.\.venv\Scripts\python.exe -m scripts.build_manifest --dataset-root data/raw/PKLot --manifest configs/pklot_manifest.csv --report outputs/pklot_manifest_report.json
```

The current folders follow `camera/weather/date`, so the generator reads
`UFPR05` and `Cloudy` from their paths. Preserve this structure when adding
data. If camera or weather is absent from paths, provide `--camera` and
`--weather` when building a manifest for a known single-source subset. For a
larger PKLot tree, change `--dataset-root` and the output filenames; the same
command scans subdirectories recursively.

The CSV contains paths relative to `--dataset-root`, plus camera, weather,
date, capture session, and split. Consumers resolve image and XML paths against
the same dataset root. The JSON report counts valid pairs and distributions by
camera, weather, date, and split; it also lists missing partners and invalid
pairs. The generated report is local under `outputs/`. The small subset CSV in
`configs/` can be versioned without including images or XML files.

Splits use a fixed seed (`--seed`, default `42`) and keep every capture date in
one split, including across cameras. If no date is found, the containing
directory acts as the session. The manifest records its format version and the
report records the seed. The current three-day subset has 180 valid pairs:
106 in `train` (April 13), 18 in `validation` (April 12), and 56 in `test`
(April 14), using the default seed. Nine parking spaces in three April 13 XML
files have no valid occupancy label; those labels cannot be used for evaluation.
Keep the generated test split untouched during threshold selection.

### Three-camera evaluation and held-out test

The versioned `configs/eval_expanded_final.csv` combines 216 validation images
with 72 test images across PUCPR, UFPR04, and UFPR05 under cloudy, rainy, and
sunny conditions. Each test camera/weather group contributes eight images from
one capture day absent from validation and the original three-day manifest.
The dataset root must be the directory containing the three camera folders.

```powershell
$datasetRoot = 'D:\path\to\PKLot'
.\.venv\Scripts\python.exe -m scripts.evaluate_dataset --dataset-root $datasetRoot --manifest configs/eval_expanded_final.csv --calibrate --model models/yolo11n.pt --conf 0.15 --imgsz 1920 --device cpu --output-dir outputs/final_validation
.\.venv\Scripts\python.exe -m scripts.evaluate_dataset --dataset-root $datasetRoot --manifest configs/eval_expanded_final.csv --final-test outputs/final_validation/selection.json --output-dir outputs/final_test
```

Calibration selects the highest occupied-class micro F1 on validation, then
locks the rule, detector settings, manifest hash, and model hash in
`selection.json`. The final command evaluates the full test split with those
settings. It writes per-image results, summary metrics by camera and weather,
error cases, and run metadata under `outputs/`.

| Split | Images | Evaluated spaces | Excluded labels | Occupied F1 |
|---|---:|---:|---:|---:|
| Validation | 216 | 12,066 | 30 | 94.15% |
| Held-out test | 72 | 4,028 | 4 | 93.01% |

The winning configuration was `yolo11n.pt`, `conf=0.15`, `imgsz=1920`, and
`center`. On test it recorded TP 1,078, TN 2,788, FP 0, and FN 162; the
largest concentration of missed occupied spaces was in PUCPR rainy images.
The test-day selection was revised once after an annotation-quality check
found many missing labels in the first selection. Both runs and the limits of
these results are documented in [the evaluation guide](docs/evaluation.md).

---

## 10. Running Tests

The project uses `pytest` for automated testing.

Run all tests:

```powershell
.\.venv\Scripts\python.exe -m pytest
```

Run a specific test file:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_occupancy.py
```

Run the INT-01 integration tests:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_pipeline.py
```

These tests use a simulated detector with real XML/JSON loading, geometry
classification, rendering, and image saving. They require no downloaded weights
or GPU. The separate INT-02 real-model validation processed the fixed 20-image
sample and all 106 images in the original training subset.

The current suite also covers the GUI runner, rule selection, manifests,
calibration, and final-test isolation. The latest full local run passed
235 tests. Dataset and real-model experiments are documented separately in
[the evaluation guide](docs/evaluation.md).

Additional unit tests should be implemented as the project evolves.

Important components to test include:

- Polygon and bounding-box intersections
- Parking occupancy classification
- Threshold validation
- Dataset annotation parsing
- Prediction accuracy calculations

### Occupancy metrics

`evaluate_occupancy(predicted, ground_truth)` compares matching parking-space
IDs, with `True` (occupied) as the positive class. It returns TP, TN, FP, FN,
accuracy, precision, recall, F1, and the IDs excluded because a prediction or
valid reference label is missing. Undefined rates use `0.0` when their
denominator is zero. Duplicate IDs must be caught before constructing the
input dictionaries, as the XML parser and geometry code do.

`summarize_evaluations(image_results)` reports `micro` metrics from the total
spot counts and `macro` metrics as the mean of per-image rates. Images with no
matching labeled spots are excluded from that mean and reported separately.

```python
from src.evaluation.metrics import evaluate_occupancy, summarize_evaluations

first_image = evaluate_occupancy(
    {"A1": True, "A2": False},
    {"A1": True, "A2": True},
)
summary = summarize_evaluations([first_image])
```

---

## 11. Development Roadmap

The MVP, GUI, dataset evaluation, rule comparison, and three-camera test are
implemented. The items below describe the project phases and possible further
experiments; fine-tuning, mask-based occupancy, and temporal filtering are not
part of the measured pipeline.

### Phase 1 — Project Setup

- Initialize the Python project.
- Configure PyCharm and Python 3.13.
- Install dependencies.
- Configure Git and GitHub.
- Verify YOLO vehicle detection.

### Phase 2 — Dataset Exploration

- Download and analyze PKLot.
- Understand XML annotations.
- Implement annotation parsing.
- Visualize parking polygons using OpenCV.

### Phase 3 — Parking Occupancy Detection

- Implement vehicle detection using YOLO.
- Associate vehicle detections with parking spaces.
- Develop geometric occupancy algorithms.
- Classify parking spaces as free or occupied.

### Phase 4 — Algorithm Improvements

- Optimize intersection and coverage calculations.
- Experiment with confidence thresholds.
- Explore semantic or instance segmentation.
- Investigate temporal filtering for sequential images.
- Improve robustness under different weather conditions.

### Phase 5 — AI Model Experiments

- Evaluate pretrained YOLO models.
- Experiment with model fine-tuning.
- Compare vehicle detection and segmentation approaches.
- Investigate custom occupancy classification models.

### Phase 6 — Evaluation

Evaluate the algorithms using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix

Training, validation, and testing data should be separated by capture session, day, or camera when appropriate to reduce data leakage.

Compare performance under different environmental conditions, including sunny, cloudy, and rainy weather.

---

## 12. Team Collaboration

The project is developed by two team members.

A suggested division of responsibilities is:

### AI and Model Development

- YOLO integration
- AI model selection
- Model training and fine-tuning
- Detection optimization
- AI model evaluation

### Computer Vision and Parking Logic

- PKLot annotation processing
- OpenCV preprocessing
- Parking-space polygon extraction
- Occupancy classification algorithms
- Result visualization

Both team members participate in integration, testing, optimization, and evaluation.

---

## 13. Git Workflow

Use separate branches for implementing new functionality.

### Create a feature branch

```powershell
git switch -c feature/pklot-parser
```

### Commit changes

```powershell
git add .
git commit -m "feat: add PKLot annotation parser"
```

### Push the branch

```powershell
git push -u origin feature/pklot-parser
```

Create a Pull Request on GitHub to review and merge changes into `main`.

### Important Git Rules

Do not commit:

- Python virtual environments
- Original PKLot dataset files
- Large AI model weights
- Generated detection results
- IDE-specific settings
- Temporary files

These files are excluded through `.gitignore`.

---

## 14. Troubleshooting

### Python 3.13 is not recognized

Verify the Python installation:

```powershell
py -3.13 --version
```

Ensure Python 3.13 is correctly installed and available through the Python launcher.

### ModuleNotFoundError

Verify the interpreter configured in PyCharm.

Reinstall dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Input image not found

Verify the image path and make sure the command is executed from the project root.

### YOLO model cannot be downloaded

Check the internet connection. The pretrained model must be downloaded before the first inference unless its weights already exist locally.

### Image dimensions do not match

Ensure `image_width`, `image_height`, and the parking polygons in the configuration correspond to the input image.

### GPU is not detected

GPU acceleration is optional for the starter application.

For NVIDIA acceleration, verify the installed PyTorch build and CUDA compatibility.

---

## 15. Project Repository

GitHub repository:

https://github.com/andrei-mandroc/Semantic-Parking-Detector

**University course:** Image Processing and Computer Vision (IOC)

**Project topic:** Detection of free and occupied parking spaces using the PKLot dataset, OpenCV, and AI.
