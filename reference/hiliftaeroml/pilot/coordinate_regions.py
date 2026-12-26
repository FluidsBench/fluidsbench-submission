"""Coordinate-only CRM-HL proxies, not component labels or wall distances.

V2 uses the surface bounds midpoint for the volume and for surface x and y.
Surface z is anchored above the lowest surface point, not the tail-dominated
midpoint. Both domains use the native axes (x aft, y spanwise, z up), in
full-scale inches divided by the public CSV chordRef. AoA changes the
freestream, not these axes. This is not the historical checkpoint frame.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .contracts import ContractError

DEFINITION_ID = "hiliftaeroml-coordinate-regions-v2"

# Retain the v1 band scale as an axis-wise margin on the measured airframe
# bounds (0.02 * 275.8 = 5.516 in on CRM-HL), NOT a point-to-wall test.
_MARGIN_CHORDS = 0.02


def _points(xyz_in: np.ndarray) -> np.ndarray:
    points = np.asarray(xyz_in, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not np.all(np.isfinite(points)):
        raise ContractError("regional coordinates must be a finite (N, 3) array")
    return points


@dataclass(frozen=True)
class BodyFrame:
    """Per-case surface extrema and reference chord, all in native inches."""

    lower_in: tuple[float, float, float]
    upper_in: tuple[float, float, float]
    chord_ref: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.chord_ref) or self.chord_ref <= 0:
            raise ContractError("regional reference chord must be finite and positive")
        bounds = _points([self.lower_in, self.upper_in])
        if np.any(bounds[0] > bounds[1]):
            raise ContractError("regional surface bounds are reversed")

    @property
    def center_in(self) -> tuple[float, float, float]:
        return tuple((lo + hi) / 2 for lo, hi in zip(self.lower_in, self.upper_in, strict=True))

    @classmethod
    def from_surface(cls, xyz_in: np.ndarray, chord_ref: float, *, chunk_size: int) -> BodyFrame:
        """Scan the full surface map in bounded blocks, never the volume extent."""
        if chunk_size < 1 or len(xyz_in) == 0:
            raise ContractError("regional frame requires surface points and a positive chunk size")
        lower = np.full(3, np.inf)
        upper = np.full(3, -np.inf)
        for start in range(0, len(xyz_in), chunk_size):
            points = _points(xyz_in[start : start + chunk_size])
            lower = np.minimum(lower, points.min(axis=0))
            upper = np.maximum(upper, points.max(axis=0))
        return cls(tuple(lower.tolist()), tuple(upper.tolist()), chord_ref)


def classify(domain: str, xyz_in: np.ndarray, frame: BodyFrame) -> np.ndarray:
    """Return one uint8 code per native point in the supplied chunk, in order."""
    points = _points(xyz_in)
    if domain == "surface":
        # CRM-HL wing cuts span z=109..270 in. Center the wing band at
        # z_min + 5/8 chord (~190 in), independent of the vertical tail.
        cx, cy, _ = frame.center_in
        cz = frame.lower_in[2] + 0.625 * frame.chord_ref
        x, y, z = ((points - (cx, cy, cz)) / frame.chord_ref).T
        # Include the innermost cut (y >= 182 in). Keep the installation
        # envelope below the wing cuts at its span (y ~290..483 in).
        wing = (-1.75 <= x) & (x < 1.85) & (-0.35 <= z) & (z < 0.35)
        inner = wing & (-1.50 <= y) & (y < -0.25)
        outer = wing & (-0.25 <= y) & (y < 2.50)
        installation = (
            (-2 <= x) & (x < 0.25) & (-1.05 <= y) & (y < -0.35) & (-0.75 <= z) & (z < -0.25)
        )
        codes = np.full(len(points), 3, dtype=np.uint8)
        codes[outer], codes[inner], codes[installation] = 2, 1, 0
        return codes
    if domain != "volume":
        raise ContractError("unknown regional domain")

    # Compare box faces in native inches to avoid round trips at the boundaries.
    margin = _MARGIN_CHORDS * frame.chord_ref
    lower = np.asarray(frame.lower_in) - margin
    upper = np.asarray(frame.upper_in) + margin
    tight = np.all((lower <= points) & (points < upper), axis=1)
    x, y, z = ((points - frame.center_in) / frame.chord_ref).T
    # Translate the old [1.5, 5) chord interval to the aft surface limit.
    # Otherwise the full-length body box can consume almost the entire wake.
    # Preserve its 3.5-chord length and transverse limits; the first 0.02
    # chord inside the padded box still belongs to the airframe.
    aft = frame.upper_in[0]
    wake = (
        (aft <= points[:, 0])
        & (points[:, 0] < aft + 3.5 * frame.chord_ref)
        & (np.abs(y) < 2.75)
        & (-1.50 <= z)
        & (z < 1.50)
    )
    near = (-5 <= x) & (x < 5) & (np.abs(y) < 5) & (-4 <= z) & (z < 4)
    # Assign lowest priority first: tight > wake > surrounding > remainder.
    codes = np.full(len(points), 3, dtype=np.uint8)
    codes[near] = 2
    codes[wake] = 1
    codes[tight] = 0
    return codes
