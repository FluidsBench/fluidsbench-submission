"""Ground-Wing interface to the shared bounded NPZ prediction transport.

Format ``ground-wing-native-prediction-chunks-v1``:

* ``ground_wing_surface_native_cells``: CellData, one row per native VTP
  polygon in raw cell order; fields ``MeanPressureCoefficient`` (1) and
  ``MeanWallShearStress`` (3, Pa).
* ``ground_wing_volume_native_points``: PointData, one row per native VTU
  point inside the training box, in box-row order: row k is the k-th raw point
  ID whose box-mask bit is set. Fields ``MeanPressureCoefficient`` (1) and
  ``DimensionlessMeanVelocity`` (3, U/U_inf).

The shared parser rejects gaps, overlaps, wrong row counts, non-finite values
and a wrong association. This module adds a writer for participants.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Mapping

import numpy as np

from reference.drivaerml.prediction_chunks import (
    CANDIDATE_ARTIFACT_ROLE,
    CANDIDATE_FORMAT_VERSION,
    GROUND_WING_FORMAT,
    RAW_CELL_ID_FIELD,
    PredictionChunk,
    PredictionChunkError,
    PredictionChunkManifest,
    iter_prediction_chunks,
    load_prediction_chunk_manifest as _load_shared_manifest,
    support_association,
    support_field_components,
)

SURFACE_SUPPORT_ID = "ground_wing_surface_native_cells"
VOLUME_SUPPORT_ID = "ground_wing_volume_native_points"
SUPPORT_IDS = frozenset({SURFACE_SUPPORT_ID, VOLUME_SUPPORT_ID})
MAX_ROWS_PER_CHUNK = 1_000_000


def load_prediction_chunk_manifest(path: str | Path) -> PredictionChunkManifest:
    """Load one manifest and fail closed unless it is a Ground-Wing support."""

    manifest = _load_shared_manifest(path)
    if manifest.support_id not in SUPPORT_IDS:
        raise PredictionChunkError(f"support_id {manifest.support_id!r} is not a Ground-Wing native support")
    return manifest


def read_prediction(manifest_path: str | Path, expected_rows: int) -> dict[str, np.ndarray]:
    """Read every chunk of one manifest into float64 arrays in row order."""

    manifest = load_prediction_chunk_manifest(manifest_path)
    if manifest.total_row_count != expected_rows:
        raise PredictionChunkError(
            f"{manifest.support_id}: {manifest.total_row_count} rows, expected {expected_rows}"
        )
    components = support_field_components(manifest.support_id)
    result = {
        name: np.empty((expected_rows,) if k == 1 else (expected_rows, k), dtype=np.float64)
        for name, k in components.items()
    }
    for chunk in iter_prediction_chunks(manifest):
        start, stop = chunk.descriptor.raw_cell_id_start, chunk.descriptor.raw_cell_id_stop
        for name, k in components.items():
            value = np.asarray(chunk.field(name), dtype=np.float64)
            result[name][start:stop] = value.reshape(stop - start) if k == 1 else value.reshape(stop - start, k)
    return result


def write_prediction(
    directory: str | Path,
    case_id: str,
    support_id: str,
    fields: Mapping[str, np.ndarray],
    *,
    rows_per_chunk: int = MAX_ROWS_PER_CHUNK,
    dtype: str = "<f4",
) -> Path:
    """Write one manifest and its NPZ chunks. Return the manifest path."""

    if support_id not in SUPPORT_IDS:
        raise PredictionChunkError(f"unknown Ground-Wing support {support_id!r}")
    components = support_field_components(support_id)
    if set(fields) != set(components):
        raise PredictionChunkError(f"{support_id} needs exactly the fields {sorted(components)}")
    rows = {np.asarray(v).shape[0] for v in fields.values()}
    if len(rows) != 1:
        raise PredictionChunkError("all fields need the same row count")
    total = rows.pop()
    if not 0 < rows_per_chunk <= MAX_ROWS_PER_CHUNK:
        raise PredictionChunkError(f"rows_per_chunk must be 1 ... {MAX_ROWS_PER_CHUNK}")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    chunks = []
    for index, start in enumerate(range(0, total, rows_per_chunk)):
        stop = min(start + rows_per_chunk, total)
        name = f"chunk-{index:05d}.npz"
        arrays = {RAW_CELL_ID_FIELD: np.arange(start, stop, dtype="<i8")}
        for field, k in components.items():
            value = np.ascontiguousarray(np.asarray(fields[field])[start:stop], dtype=dtype)
            arrays[field] = value.reshape(stop - start) if k == 1 else value.reshape(stop - start, k)
        path = directory / name
        np.savez(path, **arrays)
        chunks.append(
            {
                "chunk_index": index,
                "file": name,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "row_count": stop - start,
                "raw_cell_id_start": start,
                "raw_cell_id_stop": stop,
            }
        )
    manifest = {
        "format": GROUND_WING_FORMAT,
        "format_version": CANDIDATE_FORMAT_VERSION,
        "artifact_role": CANDIDATE_ARTIFACT_ROLE,
        "case_id": case_id,
        "support_id": support_id,
        "association": support_association(support_id),
        "total_row_count": total,
        "field_components": dict(components),
        "chunks": chunks,
    }
    path = directory / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return path


__all__ = [
    "GROUND_WING_FORMAT",
    "MAX_ROWS_PER_CHUNK",
    "SUPPORT_IDS",
    "SURFACE_SUPPORT_ID",
    "VOLUME_SUPPORT_ID",
    "PredictionChunk",
    "PredictionChunkError",
    "PredictionChunkManifest",
    "load_prediction_chunk_manifest",
    "read_prediction",
    "write_prediction",
]
