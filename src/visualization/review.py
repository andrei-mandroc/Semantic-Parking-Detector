"""Export the INT-02 diagnostic report and a local visual review interface."""
from __future__ import annotations

import csv
import json
from pathlib import Path


def export_validation_report(report: dict, rows: list[dict[str, str]], output_dir: str | Path) -> Path:
    """Write portable relative image links, selected pairs, JSON, CSV, and HTML."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
    )
    with (destination / "selected_manifest.csv").open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    fields = [
        "image_path", "xml_path", "split", "status", "error", "width", "height",
        "vehicle_count", "space_count", "occupied_count", "prediction_ms", "total_ms",
        "false_positive_ids", "false_negative_ids", "unknown_label_ids",
    ]
    with (destination / "checks.csv").open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(report["records"])
    template = Path(__file__).with_name("parking_review.html").read_text(encoding="utf-8")
    # A manifest filename must not be able to close the embedded JSON script tag.
    payload = json.dumps(report, ensure_ascii=True).replace("<", "\\u003c")
    html_path = destination / "review.html"
    html_path.write_text(template.replace("__REPORT_JSON__", payload), encoding="utf-8")
    return html_path
