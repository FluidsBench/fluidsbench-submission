"""Ground-Wing per-case metrics and dataset reductions on native-order arrays.

Every array is in raw native order: surface arrays follow the raw VTP cell
order, volume arrays follow the raw VTU point order of the points inside the
training box. Truth and prediction use the same code, so a perfect prediction
gives a relative L2 of 0 and an R2 of 1.

* Field relative L2: ``100 sqrt(sum w |p - t|^2) / sqrt(sum w |t|^2)``, with
  the componentwise vector difference, not the difference of magnitudes.
  Per-case sums are additive, so chunked inference gives the same result.
* Forces: integrated from the predicted surface fields with the outward
  OpenFOAM area vectors of the native polygons. Participants cannot submit
  force coefficients.
* R2: identity-line R2, ``1 - SSE / SST`` against the truth mean. It is not
  the squared correlation coefficient.
* Profiles: the predicted value at the frozen native entity of each sample,
  with segment trapezoid weights normalised per series. Unsupported samples
  are not scored and gaps are never bridged.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

U_INF_M_PER_S = 50.0
RHO_INF_KG_PER_M3 = 1.18858
REFERENCE_AREA_M2 = 1.0
Q_INF_PA = 0.5 * RHO_INF_KG_PER_M3 * U_INF_M_PER_S**2


class GroundWingMetricError(ValueError):
    """A prediction or truth array violates the scoring contract."""


def require_finite(name: str, array: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    value = np.asarray(array)
    if value.shape != shape:
        raise GroundWingMetricError(f"{name}: shape {value.shape}, expected {shape}")
    if not np.issubdtype(value.dtype, np.floating):
        raise GroundWingMetricError(f"{name}: dtype {value.dtype} is not floating point")
    if not np.isfinite(value).all():
        raise GroundWingMetricError(f"{name}: contains non-finite values")
    return value.astype(np.float64, copy=False)


@dataclass(frozen=True)
class L2Sums:
    """Additive sufficient statistics of one relative L2."""

    error: float
    truth: float
    count: int

    def __add__(self, other: "L2Sums") -> "L2Sums":
        return L2Sums(self.error + other.error, self.truth + other.truth, self.count + other.count)

    def percent(self) -> float:
        if not self.truth > 0.0:
            raise GroundWingMetricError("the truth norm is zero")
        return 100.0 * math.sqrt(self.error / self.truth)

    def to_json(self) -> dict[str, Any]:
        return {"error_sum": self.error, "truth_sum": self.truth, "count": self.count}


def l2_sums(prediction: np.ndarray, truth: np.ndarray, weights: np.ndarray | None = None) -> L2Sums:
    p, t = np.asarray(prediction, np.float64), np.asarray(truth, np.float64)
    if p.shape != t.shape:
        raise GroundWingMetricError("prediction and truth shapes differ")
    difference = p - t
    if p.ndim == 2:
        error = np.einsum("ij,ij->i", difference, difference)
        norm = np.einsum("ij,ij->i", t, t)
    else:
        error, norm = difference * difference, t * t
    if weights is None:
        return L2Sums(float(math.fsum(error)), float(math.fsum(norm)), int(p.shape[0]))
    w = np.asarray(weights, np.float64)
    return L2Sums(float(math.fsum(w * error)), float(math.fsum(w * norm)), int(p.shape[0]))


def surface_forces(
    cp: np.ndarray,
    shear_pa: np.ndarray,
    outward_area_vectors: np.ndarray,
    areas: np.ndarray,
    centres: np.ndarray,
    moment_point: Sequence[float],
    reference_length: float,
) -> dict[str, float]:
    """Cd, Cl and C_m (+y, nose-up) from surface fields, as the truth builder does."""

    face = -np.asarray(cp, np.float64)[:, None] * outward_area_vectors
    face += np.asarray(shear_pa, np.float64) * (areas[:, None] / Q_INF_PA)
    force = np.sum(face, axis=0, dtype=np.longdouble).astype(np.float64) / REFERENCE_AREA_M2
    arm = centres - np.asarray(moment_point, np.float64)
    moment_y = np.sum(arm[:, 2] * face[:, 0] - arm[:, 0] * face[:, 2], dtype=np.longdouble)
    return {
        "cd": float(force[0]),
        "cl": float(force[2]),
        "c_pitch": float(moment_y) / (REFERENCE_AREA_M2 * reference_length),
    }


def identity_r2(truth: Sequence[float], prediction: Sequence[float]) -> float:
    """``1 - SSE / SST``; the identity line, not the squared correlation."""

    t, p = np.asarray(truth, np.float64), np.asarray(prediction, np.float64)
    if t.shape != p.shape or t.size < 2:
        raise GroundWingMetricError("R2 needs at least two aligned values")
    sst = float(np.sum((t - t.mean()) ** 2))
    if not sst > 0.0:
        raise GroundWingMetricError("R2 is undefined: the truth has no variance")
    return 1.0 - float(np.sum((t - p) ** 2)) / sst


def series_weights(series: Mapping[str, Any]) -> np.ndarray:
    """Segment trapezoid weights normalised to one for the series.

    The same rule as ``reference/drivaerml/dev_profiles.weights``: a segment
    gets no edge from zero to its first point, and no weight crosses an
    unsupported gap.
    """

    coordinate = np.asarray(series["coordinate"], dtype=np.float64)
    result = np.zeros(coordinate.size, dtype=np.float64)
    for segment in series["segments"]:
        start, stop = segment["emitted_index_start"], segment["emitted_index_stop"]
        edges = np.diff(coordinate[start:stop]) / 2.0
        if not np.isfinite(edges).all() or (edges <= 0.0).any():
            raise GroundWingMetricError("profile segment coordinates must increase")
        result[start : stop - 1] += edges
        result[start + 1 : stop] += edges
    if not np.isfinite(result).all() or (result < 0).any() or result.sum() <= 0.0:
        raise GroundWingMetricError("profile has invalid scoring weights")
    return result / result.sum()


def profile_prediction(
    series: Mapping[str, Any],
    surface_cp: np.ndarray | None,
    volume_velocity: np.ndarray | None,
    box_position: np.ndarray | None,
) -> np.ndarray:
    """The predicted values of one support series at its frozen native IDs.

    ``box_position`` maps a raw volume point ID to its row in the box-ordered
    prediction, or -1 for a point outside the box.
    """

    if series["native_association"] == "CellData":
        if surface_cp is None:
            raise GroundWingMetricError("a surface prediction is required for Cp profiles")
        return np.asarray(surface_cp, np.float64)[np.asarray(series["raw_native_cell_id"], np.int64)]
    if volume_velocity is None or box_position is None:
        raise GroundWingMetricError("a volume prediction is required for velocity profiles")
    rows = box_position[np.asarray(series["raw_native_point_id"], np.int64)]
    if (rows < 0).any():
        raise GroundWingMetricError(f"{series['station_id']}: a profile point is outside the training box")
    return np.linalg.norm(np.asarray(volume_velocity, np.float64)[rows], axis=1)


@dataclass(frozen=True)
class ProfileSums:
    """Weighted sufficient statistics for a flattened R2 over many series."""

    sse: float
    weight: float
    weighted_truth: float
    weighted_truth_sq: float

    def __add__(self, other: "ProfileSums") -> "ProfileSums":
        return ProfileSums(
            self.sse + other.sse,
            self.weight + other.weight,
            self.weighted_truth + other.weighted_truth,
            self.weighted_truth_sq + other.weighted_truth_sq,
        )

    def r2(self) -> float:
        mean = self.weighted_truth / self.weight
        sst = self.weighted_truth_sq - self.weight * mean * mean
        if not sst > 0.0:
            raise GroundWingMetricError("profile R2 is undefined: the truth has no variance")
        return 1.0 - self.sse / sst

    def to_json(self) -> dict[str, float]:
        return {
            "sse": self.sse,
            "weight": self.weight,
            "weighted_truth": self.weighted_truth,
            "weighted_truth_sq": self.weighted_truth_sq,
        }

    @classmethod
    def from_json(cls, value: Mapping[str, float]) -> "ProfileSums":
        return cls(value["sse"], value["weight"], value["weighted_truth"], value["weighted_truth_sq"])


ZERO_PROFILE = ProfileSums(0.0, 0.0, 0.0, 0.0)


def profile_sums(series: Mapping[str, Any], predicted: np.ndarray) -> ProfileSums:
    truth = np.asarray(series["value"], np.float64)
    predicted = np.asarray(predicted, np.float64)
    if predicted.shape != truth.shape or not np.isfinite(predicted).all():
        raise GroundWingMetricError(f"{series['station_id']}: incomplete or non-finite profile prediction")
    w = series_weights(series)
    return ProfileSums(
        float(np.sum(w * (predicted - truth) ** 2)),
        float(w.sum()),
        float(np.sum(w * truth)),
        float(np.sum(w * truth * truth)),
    )


def sum_profiles(values: Iterable[ProfileSums]) -> ProfileSums:
    total = ZERO_PROFILE
    for value in values:
        total = total + value
    return total
