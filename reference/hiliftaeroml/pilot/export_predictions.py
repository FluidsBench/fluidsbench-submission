#!/usr/bin/env python3
r"""Export one case/domain of model output into an initialized participant entry.

    python -m reference.hiliftaeroml.pilot.export_predictions --entry work/my-entry \
        --case-id geo_LHC006_AoA_4 --domain surface outputs/surface-*.npz

Use zero-padded filenames: this streaming example takes chunks in increasing
raw VTU point order (the evaluator itself also accepts unordered predictions).
Each NPZ, or dict yielded directly by your inference loop, must contain:

* raw_point_ids: int64 [N], original IDs, skipping only excluded volume rows;
* pressure: float32 [N], (P - p_inf) / q_inf;
* wall_shear: float32 [N, 3], tau_wall / q_inf (surface), OR
  velocity: float32 [N, 3], U / abs(U_inf) (volume).

Run once per required domain. No truth fields, region labels or model framework
are needed. Keep each input chunk small enough to fit in memory.
"""

import argparse
import hashlib
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .contracts import ContractError, case_identities, scope_domains
from .entry import load_entry
from .predictions import PredictionWriter


def export_predictions(
    entry: Path, case_id: str, domain: str, chunks: Iterable[Mapping[str, np.ndarray]]
) -> Path:
    """Stream model batches to PredictionWriter; return the completed manifest path."""
    document = load_entry(entry)
    if case_id not in document["test_case_ids"] or domain not in scope_domains(
        document["prediction_scope"]
    ):
        raise ContractError("case or domain is outside the declared entry")
    pin = case_identities("native")[case_id][domain]
    count, expected = pin["native_point_count"], pin["expected_count"]
    vector = "wall_shear" if domain == "surface" else "velocity"
    destination = entry / "cases" / case_id / domain
    if destination.parent.is_symlink() or (entry / "cases").is_symlink():
        raise ContractError("prediction directories must not be symbolic links")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)

    # Track gaps, not a case-sized bitmap. The contract hashes the omitted
    # raw volume IDs as a concatenation of little-endian int64 values.
    excluded = hashlib.sha256()
    remaining = count - expected

    def gap(start: int, stop: int) -> None:
        nonlocal remaining
        remaining -= stop - start
        if remaining < 0:
            raise ContractError("missing native points")
        if start < stop:
            excluded.update(np.arange(start, stop, dtype="<i8").tobytes())

    with TemporaryDirectory(dir=destination.parent) as staging:
        writer = PredictionWriter(Path(staging) / domain, domain)
        next_id = 0
        for batch in chunks:
            if set(batch) != {"raw_point_ids", "pressure", vector} or len(batch) != 3:
                raise ContractError(f"expected exactly raw_point_ids, pressure and {vector}")
            ids = np.asarray(batch["raw_point_ids"])
            pressure = np.asarray(batch["pressure"])
            vectors = np.asarray(batch[vector])
            if pressure.dtype != np.float32 or vectors.dtype != np.float32:
                raise ContractError("model outputs must be float32")
            if ids.dtype != np.int64 or ids.ndim != 1 or not ids.size:
                raise ContractError("raw_point_ids must be a nonempty int64 vector")
            if ids[0] < next_id or ids[-1] >= count or np.any(ids[1:] <= ids[:-1]):
                raise ContractError("expected increasing in-range raw IDs across all chunks")
            gap(next_id, int(ids[0]))
            for i in np.flatnonzero(np.diff(ids) > 1):
                gap(int(ids[i]) + 1, int(ids[i + 1]))
            next_id = int(ids[-1]) + 1
            # PredictionWriter checks field shapes and finiteness and hashes each array.
            writer.write_chunk(ids, pressure=pressure, **{vector: vectors})
        gap(next_id, count)
        if remaining or (domain == "volume" and excluded.hexdigest() != pin["excluded_raw_ids_sha256"]):
            raise ContractError("coverage differs from the pinned native point IDs")
        writer.finish()
        writer.root.rename(destination)
    return destination / "manifest.json"


def npz_chunks(paths: Iterable[Path]) -> Iterator[Mapping[str, np.ndarray]]:
    for path in paths:
        with np.load(path, allow_pickle=False) as batch:
            yield batch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--entry", type=Path, required=True)
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--domain", choices=("surface", "volume"), required=True)
    parser.add_argument("chunks", type=Path, nargs="+", metavar="CHUNK.npz")
    args = parser.parse_args()
    print(export_predictions(args.entry, args.case_id, args.domain, npz_chunks(args.chunks)))


if __name__ == "__main__":
    main()
