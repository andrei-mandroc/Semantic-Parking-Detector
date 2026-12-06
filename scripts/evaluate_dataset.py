"""Evaluate PKLot occupancy, calibrate rules on validation, or run the fixed test."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import posixpath
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from src.data.manifest import read_manifest, select_manifest_rows
from src.detection.yolo_detector import VehicleDetector
from src.evaluation.evaluator import (
    BASELINE,
    BENCHMARK_RULES,
    Rule,
    evaluate_dataset,
    export_evaluation,
    summarize_dataset,
    write_csv,
)


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--calibrate", action="store_true", help="Compare rules only on validation")
    mode.add_argument("--final-test", type=Path, metavar="SELECTION_JSON",
                      help="Evaluate only the validation winner on the complete test split")
    parser.add_argument("--manifest", type=Path, default=Path("configs/pklot_manifest.csv"))
    parser.add_argument("--dataset-root", type=Path, default=Path("data/raw/PKLot"))
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for the run")
    parser.add_argument("--split", choices=("train", "validation"))
    parser.add_argument("--limit", type=int, help="Evenly spaced pairs (0 or omitted selects the whole split)")
    parser.add_argument("--method", choices=("overlap", "center"))
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--model", type=Path, help="Local YOLO weights (default: models/yolo11n.pt)")
    parser.add_argument("--conf", type=float, help="YOLO confidence (default: 0.25)")
    parser.add_argument("--imgsz", type=int, help="YOLO inference size (default: 640)")
    parser.add_argument("--device", help="YOLO device (default: cpu)")
    args = parser.parse_args()
    if args.calibrate and any(value is not None for value in (args.split, args.method, args.threshold)):
        parser.error("--calibrate fixes the validation split and compares the built-in rules")
    if args.final_test and any(value is not None for value in (
        args.split, args.limit, args.method, args.threshold, args.conf, args.imgsz, args.device,
    )):
        parser.error("--final-test uses the whole test split and the configuration from selection.json")
    return args


def _verify_split_isolation(rows: list[dict[str, str]]) -> None:
    for field in ("image_path", "xml_path", "session"):
        splits = {}
        for row in rows:
            value = (row[field] or "").strip().casefold()
            if not value:
                raise ValueError(f"Every pair needs a nonempty {field} for calibration and final test")
            if field != "session":
                value = posixpath.normpath(value.replace("\\", "/"))
            if splits.setdefault(value, row["split"]) != row["split"]:
                raise ValueError(f"Manifest shares {field} across splits: {row[field]}")


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _run(args: argparse.Namespace) -> int:
    root = args.dataset_root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {root}")
    output = args.output_dir.resolve()
    if output.is_relative_to(root):
        raise ValueError("Output directory must be outside the raw dataset")
    manifest_hash = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    manifest = read_manifest(args.manifest, ("image_path", "xml_path", "split", "camera", "weather", "session"))
    if args.calibrate or args.final_test:
        _verify_split_isolation(manifest)

    if args.final_test:
        selection = json.loads(args.final_test.read_text(encoding="utf-8"))
        if selection["split"] != "validation" or selection["manifest_sha256"] != manifest_hash:
            raise ValueError("Final test requires a validation selection from the same manifest")
        settings = selection["detector"]
        model = args.model or Path(settings["model"])
        rules = (Rule(**selection["rule"]),)
        split, limit = "test", 0
    else:
        model = args.model or Path("models/yolo11n.pt")
        settings = {
            "conf": args.conf if args.conf is not None else 0.25,
            "imgsz": args.imgsz if args.imgsz is not None else 640,
            "device": args.device if args.device is not None else "cpu",
        }
        split, limit = args.split or "validation", args.limit or 0
        if args.calibrate:
            rules = BENCHMARK_RULES
        else:
            threshold = args.threshold
            if threshold is None and args.method != "center":
                threshold = BASELINE.threshold
            rules = (Rule(args.method or BASELINE.method, threshold),)

    model_hash = hashlib.sha256(model.read_bytes()).hexdigest()
    if args.final_test and model_hash != settings["model_sha256"]:
        raise ValueError("Final test weights differ from the calibration weights")
    settings = {**settings, "model": model.as_posix(), "model_sha256": model_hash}
    rows = select_manifest_rows(manifest, split, limit)

    output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    detector = VehicleDetector(
        str(model), conf=settings["conf"], imgsz=settings["imgsz"], device=settings["device"],
    )
    load_ms = (perf_counter() - started) * 1000
    records = evaluate_dataset(rows, root, detector, rules)
    summaries = summarize_dataset(records)
    export_evaluation(output, records, summaries, settings)
    overall = [row for row in summaries if row["group"] == "all"]

    cases = []
    for rule in rules:
        scored = [row for row in records if row["status"] == "ok"
                  and (row["method"], row["threshold"]) == (rule.method, rule.threshold)]
        for field in ("fp", "fn"):
            worst = max(scored, key=lambda row: row[field], default=None)
            if worst and worst[field]:
                cases.append({**worst, "case": field})
    write_csv(output / "error_cases.csv", cases, (
        "method", "threshold", "case", "image_path", "xml_path", "camera", "weather", "split",
        "fp", "fn", "false_positive_ids", "false_negative_ids",
    ))

    metadata = {
        "manifest": args.manifest.as_posix(), "manifest_sha256": manifest_hash,
        "split": split, "limit": limit, "detector": settings,
        "model_load_ms": round(load_ms, 3), "rules": [asdict(rule) for rule in rules],
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "ultralytics": version("ultralytics"),
            "torch": version("torch"),
        },
    }
    _write_json(output / "run.json", metadata)
    for row in overall:
        print(f"{row['method']} {row['threshold'] or ''} | {split} | "
              f"F1={row['f1']:.4f} | TP={row['tp']} TN={row['tn']} FP={row['fp']} FN={row['fn']} | "
              f"excluded={row['excluded_spots']} | failed={row['failed_images']}")
    print(f"Reports: {output}")
    if any(row["failed_images"] or not row["evaluated_spots"] for row in overall):
        print("Evaluation is incomplete. See per_image.csv for errors and excluded spots.")
        return 1
    if args.calibrate:
        winner = max(overall, key=lambda row: (row["f1"], row["precision"]))
        _write_json(output / "selection.json", {
            **metadata, "criterion": "Highest micro F1, then precision, then first listed rule",
            "rule": {"method": winner["method"], "threshold": winner["threshold"]},
            "validation_metrics": winner,
        })
        print(f"Selected on validation: {winner['method']} {winner['threshold'] or ''}")
    return 0


def main() -> None:
    args = _arguments()
    try:
        raise SystemExit(_run(args))
    except (OSError, ValueError, RuntimeError, TypeError, KeyError) as error:
        raise SystemExit(f"Evaluation failed: {error}") from None


if __name__ == "__main__":
    main()
