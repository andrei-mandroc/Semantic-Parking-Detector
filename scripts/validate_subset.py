"""Run INT-02 on non-test PKLot pairs and export a local visual review."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import platform
import time

import cv2
import torch
import ultralytics

from src.detection.yolo_detector import VehicleDetector
from src.validation import run_validation, select_validation_rows
from src.visualization.review import export_validation_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("configs/pklot_manifest.csv"))
    parser.add_argument("--dataset-root", type=Path, default=Path("data/raw/PKLot"))
    parser.add_argument("--split", choices=("train", "validation"), default="train")
    parser.add_argument("--limit", type=int, default=20, help="Evenly spaced pairs; 0 processes the whole split")
    parser.add_argument("--model", default="models/yolo11n.pt")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threshold", type=float, default=0.15)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or Path("outputs") / datetime.now().strftime("int02_%Y%m%d_%H%M%S")
    try:
        if not 0 < args.threshold <= 1:
            raise ValueError("threshold must be in (0, 1]")
        if output.resolve().is_relative_to(args.dataset_root.resolve()):
            raise ValueError("Validation output must be outside the raw dataset")
        rows = select_validation_rows(args.manifest, args.split, args.limit)
        started = time.perf_counter()
        detector = VehicleDetector(args.model, conf=args.conf, imgsz=args.imgsz, device=args.device)
        model_load_ms = round((time.perf_counter() - started) * 1000, 2)
        report = run_validation(rows, args.dataset_root, detector, output, args.threshold)
        model_path = Path(args.model)
        report["metadata"] = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "model": args.model,
            "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest() if model_path.is_file() else None,
            "conf": args.conf, "imgsz": args.imgsz, "device": args.device,
            "threshold": args.threshold, "split": args.split, "limit": args.limit,
            "selection": "Evenly spaced over sorted image paths; no random sampling",
            "manifest": args.manifest.as_posix(),
            "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
            "model_load_ms": model_load_ms, "python": platform.python_version(),
            "torch": torch.__version__, "ultralytics": ultralytics.__version__,
            "opencv": cv2.__version__, "platform": platform.platform(),
        }
        html_path = export_validation_report(report, rows, output)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    summary = report["summary"]
    print(f"Processed: {summary['successful_images']}/{summary['total_images']}; errors: {summary['failed_images']}")
    print(f"Images with prediction disagreements: {summary['images_with_disagreements']}")
    print(f"Visual review: {html_path.resolve()}")
    if summary["failed_images"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
