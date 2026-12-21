"""Incremental, dataset-safe storage for the supplemental experiments."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path


def write_result_records(directory: Path, stem: str, rows: list[dict], identity: tuple[str, ...]) -> list[dict]:
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / f"{stem}.json"
    existing = []
    if json_path.is_file():
        try:
            existing = json.loads(json_path.read_text(encoding="utf-8")).get("records", [])
        except (OSError, ValueError):
            pass
    merged = {tuple(str(row.get(key, "")) for key in identity): row for row in existing}
    for row in rows:
        merged[tuple(str(row.get(key, "")) for key in identity)] = row
    records = [merged[key] for key in sorted(merged)]
    fields = sorted({key for row in records for key in row})
    csv_path = directory / f"{stem}.csv"
    for path in (json_path, csv_path):
        temporary = path.with_suffix(path.suffix + ".tmp")
        try:
            if path == json_path:
                temporary.write_text(json.dumps({"records": records}, indent=2, sort_keys=True), encoding="utf-8")
            else:
                with temporary.open("w", encoding="utf-8", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(records)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    return records
