"""Locate trained matrix runs without depending on legacy experiment scripts."""
from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def resolve_main_run(dataset: str, seed: int, spec: str) -> Path | None:
    """Run directory of one paper-matrix host, preferring the matrix manifest record."""
    root = PROJECT_ROOT / "runs" / dataset / "paper_matrix"
    manifest = _read_json(root / "paper_matrix_manifest.json") or {}
    for record in manifest.get("records", []):
        if record.get("spec") == spec and int(record.get("seed", -1)) == seed:
            candidate = Path(record["run_dir"])
            if candidate.is_dir():
                return candidate
    candidate = root / spec / f"seed{seed}"
    return candidate if candidate.is_dir() else None
