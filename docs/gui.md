# Desktop parking test bench

Launch from the project root using the existing Python 3.13 environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe gui.py
```

Alternatively use `python -m src.gui`. Parking Studio uses CustomTkinter for its
rounded panels, file selectors, sliders, tabs, and result cards. The dependency
is listed in `requirements.txt`; the app runs locally without a web server.
Tkinter/Tcl support must also be present in the Python installation.

## Run a prediction

1. Click **Choose an image** under Parking image and select a PKLot image. When a sibling
   XML with the same filename stem exists, it is selected automatically. Selecting
   an image without a matching XML clears the previous annotation.
2. Select or correct the **PKLot annotation (XML)**. Image and XML filename stems
   must match, and parking polygons must fit the original image bounds.
3. Select **YOLO model weights**, normally `models/yolo11n.pt`, or the `.pt` file
   produced by the separate model work. The GUI requires a local weights file.
   To obtain the baseline on a fresh checkout, the documented INT-02 validation
   command can download it into `models/`.
4. Configure **YOLO confidence** (default `0.15`) and choose an **Occupancy rule**.
   `center` is the expanded-validation winner: a space is occupied when a vehicle
   box center falls inside its polygon. `overlap` uses the **Space coverage**
   threshold; this control is disabled for `center`.
5. Set **inference size** (default `1920`) and **device** (`cpu` by default).
   `auto` lets Ultralytics select a device; a GPU index such as `0` requires
   suitable hardware and a compatible PyTorch installation.
6. Click **Run prediction**. Importing AI libraries, model loading, image parsing,
   and inference run in a worker thread. Input controls are disabled during the
   run and the progress bar indicates activity; it does not estimate completion.

On smaller windows, scroll the input pane to reach all settings. Run and Save
buttons stay visible below that pane. Only one prediction can run at a time.
Closing the window ends the application; there is no separate Cancel operation.

## Inspect and save

- **Prediction**: translucent red/green occupancy regions and compact centered
  IDs. Enable **Vehicle boxes** to inspect detections without rerunning inference.
- **Original**: the input image.
- **Geometry**: contours and centered IDs without occupancy labels.
- **Ground truth**: XML reference labels, explicitly separated from prediction.

The summary shows vehicle counts, predicted free/occupied spots, differences from
valid XML labels, and unknown labels. Cards display Vehicles, Occupied, Available,
and Differences at a glance. The space table lists predictions and reference
values per ID. The table is collapsed initially to give the image more space;
click **Show table** to expand it. **Only differences** also includes unknown
labels in that table.
Missing labels are not treated as FREE and are excluded from comparison.

**Expand scene** hides setup, summary cards, and the table so the image can use
almost the whole window. **Back to setup** or Escape restores the workspace;
F11 toggles the expanded view.

**Fit to window** scales only the preview. Select **100%** for original pixels,
or magnify up to **400%**. The mouse wheel zooms around the pointer; drag the image
to move around it when zoomed. Inference size controls YOLO processing; preview
zoom controls display. Inference geometry and saved images always use the original
image coordinates and resolution. Preview resizing is debounced, and rendered previews
are cached at their displayed dimensions to avoid re-encoding unchanged images
when revisiting a tab.

Click **Export prediction + JSON** and choose a PNG or JPEG output, preferably in
`outputs/`. Saving `prediction.png` also writes `prediction.png.json`, containing
input paths, model/settings (including the selected rule), vehicle boxes, predictions, reference labels,
warnings, dimensions, and elapsed time. The input files cannot be overwritten.

Editing any input or parameter clears the old result and disables saving until
the next successful run. Errors appear in a dialog and the status bar; controls
are restored so the user can correct the input and retry.

The detector is reused for matching weights/inference settings. A new image,
occupancy rule, or coverage threshold can reuse it; changes to confidence, inference size, device,
or the weights file invalidate that cache. The existing detection module and
`predict(image)` contract are preserved for independent model improvements.

## Verification

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Runner tests use simulated detectors and real XML/JSON/image I/O. Widget tests
check worker completion/failure, duplicate-run prevention, invalid settings,
result invalidation, and XML auto-selection. They skip on environments without
a working Tk display; runner tests do not need a display, GPU, or model weights.

The GUI is a single-image diagnostic tool. The INT-02 HTML report remains useful
for reviewing batches; EVAL-01/EVAL-02 cover dataset metrics and parameter
selection. Comparing a displayed prediction with XML labels is not a final test
benchmark.
