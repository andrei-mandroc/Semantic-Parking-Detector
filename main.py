"""Entry point: detection + optional spot occupancy for a parking image."""
from __future__ import annotations

import argparse
from pathlib import Path
from xml.etree.ElementTree import ParseError

import cv2

from src.detection.yolo_detector import VehicleDetector
from src.pipeline import load_parking_spaces, predict_occupancy
from src.visualization.render import render_parking_result


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect vehicles and predict parking occupancy")
    parser.add_argument("--image", type=Path, required=True, help="Path to a parking-lot image")
    geometry = parser.add_mutually_exclusive_group()
    geometry.add_argument("--xml", type=Path, help="Matching PKLot XML annotation")
    geometry.add_argument(
        "--config", type=Path,
        help="Parking geometry JSON (default without --xml: configs/parking_spaces.json)",
    )
    parser.add_argument("--model", default="yolo11n.pt", help="Ultralytics pretrained weights")
    parser.add_argument("--conf", type=float, default=0.25, help="YOLO confidence threshold in (0, 1]")
    parser.add_argument("--imgsz", type=int, help="YOLO inference size (default: model setting)")
    parser.add_argument("--device", help="YOLO device, for example cpu or 0")
    parser.add_argument("--method", choices=("overlap", "center"), default="overlap",
                        help="Parking occupancy rule (default: overlap)")
    parser.add_argument("--threshold", type=float,
                        help="Minimum covered spot area (overlap only; default: 0.15)")
    parser.add_argument("--output", type=Path, help="Output image (default: outputs/<image>_annotated.jpg)")
    args = parser.parse_args()

    if not args.image.is_file():
        parser.error(f"Image not found: {args.image}")
    if not 0 < args.conf <= 1:
        parser.error("Confidence threshold must be in (0, 1]")
    if args.imgsz is not None and args.imgsz <= 0:
        parser.error("Inference size must be a positive integer")
    if args.device is not None and not args.device.strip():
        parser.error("Device must be nonempty")
    if args.method == "center" and args.threshold is not None:
        parser.error("--threshold applies only to --method overlap")
    threshold = None
    if args.method == "overlap":
        threshold = 0.15 if args.threshold is None else args.threshold
    if threshold is not None and not 0 < threshold <= 1:
        parser.error("threshold must be in (0, 1]")
    if args.xml is not None and args.image.stem != args.xml.stem:
        parser.error("Image and annotation filenames do not match")

    output = args.output or Path("outputs") / f"{args.image.stem}_annotated.jpg"
    if output.resolve() == args.image.resolve():
        parser.error("Output path must differ from the input image")

    image = cv2.imread(str(args.image))
    if image is None:
        parser.error(f"Image cannot be read: {args.image}")
    config_path = None if args.xml is not None else (args.config or Path("configs/parking_spaces.json"))
    try:
        spaces = load_parking_spaces(
            image.shape[:2], xml_path=args.xml, config_path=config_path,
        )
        detector_settings = {"conf": args.conf}
        if args.imgsz is not None:
            detector_settings["imgsz"] = args.imgsz
        if args.device is not None:
            detector_settings["device"] = args.device
        detector = VehicleDetector(args.model, **detector_settings)
        vehicles, statuses = predict_occupancy(image, spaces, detector, threshold, args.method)
        annotated = render_parking_result(image, spaces, statuses, vehicles)
        output.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(output), annotated):
            parser.error(f"Could not save output image: {output}")
    except (OSError, ParseError, ValueError, TypeError, KeyError, cv2.error) as error:
        parser.error(str(error))

    print(f"Vehicles detected: {len(vehicles)}")
    print(f"Occupancy rule: {args.method}" + (f" {threshold:g}" if threshold is not None else ""))
    if spaces:
        occupied = sum(statuses.values())
        print(f"Parking spaces: {len(spaces)} | occupied: {occupied} | free: {len(spaces)-occupied}")
    else:
        print("No parking-space polygons configured yet; vehicle detection only.")
    print(f"Saved result: {output.resolve()}")


if __name__ == "__main__":
    main()
