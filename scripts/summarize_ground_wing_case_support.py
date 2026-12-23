#!/usr/bin/env python3
"""Summarise and cross-check the Ground-Wing per-case support of all test cases.

Per-case checks run in the builder. This command adds the cross-case checks:

* every pinned case has support;
* for each geometry and station, z_SP - RH agrees over all ride heights of the
  geometry (the wing is only translated in z);
* the field-integrated forces match run_db.csv;
* an audit fit of the run_db.csv ``SCmy`` reference point, which run_db.csv
  does not state. SCmy is assumed to be the +y moment about a fixed point
  (x0, z0) with A_ref = L_ref = 1, so SCmy = M0 - z0 Cd + x0 Cl, where M0 is
  the field-integrated moment about the origin.

The command exits non-zero if a required check fails.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reference.ground_wing import profile_locations as pl  # noqa: E402

PIN = ROOT / "benchmark-specs" / "ground-wing" / "proposal" / "native-source-pin.json"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--support-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pin = json.loads(PIN.read_text())
    cases = sorted(pin["cases"])

    missing, failures = [], []
    sp = {}  # (geometry, station) -> list of z_SP - RH
    station_offsets, centre_offsets, symmetry = [], [], []
    forces, families = [], {}
    snap = 0.0
    zero_area, box_fraction = {}, []
    for case in cases:
        folder = args.support_root / case
        if not (folder / "case-support.json").exists():
            missing.append(case)
            continue
        support = json.loads((folder / "case-support.json").read_text())
        profiles = json.loads((folder / "profile-support.json").read_text())
        rh = profiles["ride_height_m"]
        for station in profiles["stations"]:
            offset = station["checks"]["sp_z_minus_target_m"]
            (centre_offsets if abs(station["y_m"]) < 1e-9 else station_offsets).append(offset)
            sp.setdefault((case[4:8], station["station_id"]), []).append(station["sp_m"][2] - rh)
        symmetry.append(profiles["summary"]["sp_symmetry_max_m"])
        for series in profiles["series"]:
            f = families.setdefault(series["family_id"], {"series": 0, "samples": 0, "unsupported": 0})
            f["series"] += 1
            f["samples"] += len(series["value"])
            f["unsupported"] += len(series["unsupported_samples"])
            if series["native_association"] == "PointData":
                snap = max(snap, series["diagnostics"]["max_snap_distance_m"] or 0.0)
        if support["surface"]["zero_area_cell_ids"]:
            zero_area[case] = support["surface"]["zero_area_cell_ids"]
        box_fraction.append(support["volume"]["box_point_count"] / support["volume"]["point_count"])
        truth = support["force_truth"]
        forces.append(
            (case, truth["cd"], truth["cl"], truth["c_pitch"], truth["moment_y_about_origin_per_q_n_m"],
             truth["published_audit"]["scmy"], truth["delta_cd"], truth["delta_cl"])
        )

    spread = max((max(v) - min(v) for v in sp.values() if len(v) > 1), default=0.0)
    if missing:
        failures.append(f"{len(missing)} cases have no support")
    if spread > pl.SP_CHECK_RIDE_HEIGHT_CONSISTENCY_M:
        failures.append(f"z_SP - RH differs by {spread} m over the ride heights of one geometry")
    for name, f in families.items():
        if f["unsupported"]:
            failures.append(f"{name}: {f['unsupported']} unsupported samples")

    report = {
        "case_count": len(cases),
        "cases_with_support": len(cases) - len(missing),
        "missing": missing,
        "sp_offset_centreline_m": [min(centre_offsets, default=0), max(centre_offsets, default=0)],
        "sp_offset_other_stations_m": [min(station_offsets, default=0), max(station_offsets, default=0)],
        "sp_symmetry_max_m": max(symmetry, default=0),
        "sp_ride_height_consistency_max_m": spread,
        "families": families,
        "max_volume_snap_distance_m": snap,
        "zero_area_cells": zero_area,
        "box_point_fraction_range": [min(box_fraction, default=0), max(box_fraction, default=0)],
    }
    if forces:
        array = np.array([f[1:] for f in forces], dtype=float)
        cd, cl, cm, m0, scmy, dcd, dcl = array.T
        report["forces"] = {
            "max_abs_delta_cd": float(np.abs(dcd).max()),
            "max_abs_delta_cl": float(np.abs(dcl).max()),
            "cd_range": [float(cd.min()), float(cd.max())],
            "cl_range": [float(cl.min()), float(cl.max())],
            "c_pitch_range": [float(cm.min()), float(cm.max())],
        }
        # SCmy - M0 = -z0 Cd + x0 Cl
        design = np.column_stack([-cd, cl])
        (z0, x0), *_ = np.linalg.lstsq(design, scmy - m0, rcond=None)
        residual = scmy - (m0 - z0 * cd + x0 * cl)
        report["scmy_audit_fit"] = {
            "assumption": "SCmy = +y moment about a fixed point (x0, 0, z0), A_ref = L_ref = 1",
            "x0_m": float(x0),
            "z0_m": float(z0),
            "max_abs_residual": float(np.abs(residual).max()),
            "rms_residual": float(np.sqrt(np.mean(residual**2))),
        }
    report["failures"] = failures
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
