"""Bounded-memory evaluation of native-point predictions on organiser-owned support."""

from __future__ import annotations

import math
import platform
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from .archive import safe_relative_path
from .contracts import (
    EVALUATOR_VERSION,
    ContractError,
    case_identities,
    contract_identity,
    require_native_release,
    scope_domains,
)
from .coordinate_regions import DEFINITION_ID, BodyFrame, classify
from .entry import load_entry
from .jsonio import canonical_json_bytes, read_json, sha256_bytes, sha256_file, write_json
from .metrics import FieldAccumulator
from .native_manifest import (
    ExplicitReferenceRecipe,
    NativeCaseInput,
    bind_native_case,
    load_explicit_recipe,
    participant_native_input,
    prepared_recipe_disclosure,
)
from .native_source import NativePointIDs, NativeVTUFields, NativeVTUSource
from .native_topology import NativeSurfaceTopology
from .native_velocity_sidecar import VolumeVelocityStencil
from .packaging import result_document, verified_entry_support
from .profiles import encode_profiles
from .rebuilt_profiles import RebuiltProfiles
from ..compact_profiles import load_compact_support_npz
from ..exact_moment_audit import (
    CompensatedIntegrals,
    coefficient_document,
    integrate_triangle_batch,
    ordered_fan_triangle_ids,
)
from .native_vtu_memmap import NativeVTUPointReader, VTUFormatError
from .regional_report import aggregate_regions

CHUNK_SIZE = 250_000

PRECISION_POLICY_IDENTITY = "tc4-native-f32-inputs-f64-reductions-cp1024-velocity-f32-v1"


def _environment_identity() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "numpy": np.__version__,
        "machine": platform.machine(),
        "system": platform.system(),
        "libc": " ".join(platform.libc_ver()),
    }


def array_file(root: Path, descriptor: dict[str, Any]) -> np.ndarray:
    path = root / safe_relative_path(descriptor["path"])
    if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root.resolve()):
        raise ContractError("array must be a regular file inside its input root")
    if sha256_file(path) != descriptor["sha256"]:
        raise ContractError(f"array checksum differs: {path.name}")
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    if array.dtype.hasobject or array.dtype.kind not in "fiub" or array.ndim not in (1, 2):
        raise ContractError("native arrays must be numeric vectors or matrices")
    if list(array.shape) != descriptor["shape"] or str(array.dtype) != descriptor["dtype"]:
        raise ContractError("native array shape or dtype differs from its manifest")
    return array


def _confirm_support_index(
    release: dict, support_identity: str | None, actual_index_sha256: str
) -> None:
    """Release-schema index-SHA map confirmation, separate from the activation gate.

    When the release document carries a support_index_sha256_map keyed by support identity,
    the run must declare its support identity (per-run confirmation) and the selected index
    hash is confirmed against the actual support index; otherwise the legacy scalar
    index_sha256 pin applies unchanged. require_native_release (the real activation gate)
    is never involved in this check and is never patched.
    """
    index_map = release.get("support_index_sha256_map")
    if index_map is not None:
        if not isinstance(index_map, dict):
            raise ContractError("native support release index-SHA map is malformed")
        if support_identity is None:
            raise ContractError(
                "support identity must be declared for per-run index confirmation"
            )
        entry = index_map.get(support_identity)
        if not isinstance(entry, dict) or not isinstance(entry.get("index_sha256"), str):
            raise ContractError(
                "declared support identity is not pinned in the release index-SHA map"
            )
        if entry["index_sha256"] != actual_index_sha256:
            raise ContractError(
                "native support is not the release-pinned index for the declared support identity"
            )
        return
    if release.get("index_sha256") != actual_index_sha256:
        raise ContractError("native support is not the release pinned by this evaluator")


def open_case_support(
    root: Path,
    case_id: str,
    *,
    demonstration: bool = False,
    support_identity: str | None = None,
) -> tuple[dict[str, Any], Path]:
    release = None if demonstration else require_native_release()
    case_root = root / "cases" / case_id
    document = read_json(case_root / "case.json")
    if (
        document.get("schema") != "hlpw6-native-case-support-v1"
        or document.get("case_id") != case_id
    ):
        raise ContractError("native case support identity differs")
    index = read_json(root / "index.json")
    if index.get("schema") != "hlpw6-native-support-index-v1":
        raise ContractError("native support release has an incompatible index")
    record = index["cases"][case_id]
    if record["sha256"] != sha256_file(case_root / "case.json"):
        raise ContractError("case support differs from its release index")
    if index.get("demonstration", False) != demonstration:
        raise ContractError("demonstration and workshop support cannot be mixed")
    if not demonstration:
        _confirm_support_index(release, support_identity, sha256_file(root / "index.json"))
    return document, case_root


def _coordinate_regions(support: dict, domain: str, *, direct: bool) -> bool:
    """Only an explicit, organizer-owned selector replaces the legacy mask path."""
    if "regional_definition_id" not in support:
        return False
    if support["regional_definition_id"] != DEFINITION_ID:
        raise ContractError("unknown regional definition ID")
    if not direct or "region_ids" in support[domain]:
        raise ContractError("coordinate regions require direct VTU support without regional masks")
    return True


def _domain(
    support: dict[str, Any],
    support_root: Path,
    predictions_root: Path,
    domain: str,
    scratch: Path,
    *,
    expected_count: int | None,
    native_source: NativeVTUSource | None = None,
    surface_weights: np.ndarray | None = None,
    volume_stencil: VolumeVelocityStencil | None = None,
    require_float32: bool = False,
    body_frame: BodyFrame | None = None,
) -> tuple[dict, dict, dict, dict]:
    fields = ("pressure", "wall_shear") if domain == "surface" else ("pressure", "velocity")
    metadata = read_json(predictions_root / "manifest.json")
    if metadata.get("schema") != "hlpw6-native-predictions-v1" or metadata.get("domain") != domain:
        raise ContractError("native prediction manifest has a different schema or domain")
    if metadata.get("basis") != "hiliftaeroml_nondimensional":
        raise ContractError("predictions must use the declared HiLiftAeroML nondimensional basis")
    source = support[domain]
    coordinate_mode = _coordinate_regions(support, domain, direct=native_source is not None)
    coordinates = None
    topology = volume_affine_error = None
    if native_source is None:
        ids = array_file(support_root, source["raw_point_ids"])
        if ids.dtype != np.dtype("int64") or ids.ndim != 1:
            raise ContractError("native raw point IDs must be an int64 vector")
        count = len(ids)
        if expected_count is not None and count != expected_count:
            raise ContractError("native support point count differs from the pinned case")
        for start in range(0, count, CHUNK_SIZE):
            block = ids[max(0, start - 1) : min(start + CHUNK_SIZE, count)]
            if np.any(block < 0) or np.any(np.diff(block) <= 0):
                raise ContractError("native support IDs must be non-negative and strictly increasing")
            if domain == "surface" and not np.array_equal(
                ids[start : start + CHUNK_SIZE],
                np.arange(start, min(start + CHUNK_SIZE, count), dtype=np.int64),
            ):
                raise ContractError(
                    "surface support must preserve all native IDs in original point order"
                )
        truths = {field: array_file(support_root, source[field]) for field in fields}
    else:
        native = NativeVTUFields(
            native_source,
            domain,
            support["reference"],
            max_read_points=CHUNK_SIZE,
            volume_stencil=volume_stencil,
        )
        ids, truths, topology = native.ids, native.truths, native.topology
        volume_affine_error = native.volume_affine_error
        count = len(ids)
        if expected_count is not None and count != expected_count:
            raise ContractError("native support point count differs from the pinned case")
        if coordinate_mode:
            # NativeVTUFields has already verified the member SHA and raw exclusions.
            # Reopen only the header and a read-only Points map, not a second field pass.
            try:
                coordinates = NativeVTUPointReader(native_source.path).coordinates_memmap()
            except VTUFormatError as exc:
                raise ContractError(f"invalid regional VTU coordinates: {exc}") from exc
            if coordinates.shape != (count + len(ids.excluded), 3) or coordinates.dtype != np.dtype("<f4"):
                raise ContractError("regional VTU coordinates differ from the native point layout")
            if domain == "surface":
                body_frame = BodyFrame.from_surface(
                    coordinates, support["reference"]["chord_ref"], chunk_size=CHUNK_SIZE
                )
            elif body_frame is None:
                raise ContractError("volume regions require the native surface frame")
    weights = surface_weights
    if domain == "surface" and weights is None:
        weights = array_file(support_root, source["weights"])
    if weights is not None and weights.shape != (count,):
        raise ContractError("surface quadrature must have one weight per native point")
    if weights is not None and weights.dtype != np.dtype("float32"):
        raise ContractError("surface quadrature must preserve the published float32 sidecar")
    regions = array_file(support_root, source["region_ids"]) if "region_ids" in source else None
    mapped, accumulators, equal, region_accumulators = {}, {}, {}, {}
    for field in fields:
        components = 1 if field == "pressure" else 3
        shape = (count,) if components == 1 else (count, 3)
        if truths[field].shape != shape:
            raise ContractError("native truth field has an incorrect shape")
        mapped[field] = np.lib.format.open_memmap(
            scratch / f"{domain}-{field}.npy", mode="w+", dtype=np.float64, shape=shape
        )
        accumulators[field], equal[field] = (
            FieldAccumulator(components),
            FieldAccumulator(components),
        )
        region_accumulators[field] = [FieldAccumulator(components) for _ in range(4)]
    seen = np.memmap(scratch / f"{domain}-seen.bin", dtype=np.uint8, mode="w+", shape=(count,))
    seen[:] = 0
    if regions is not None and (regions.shape != (count,) or regions.dtype != np.dtype("uint8")):
        raise ContractError("regional native support must be a uint8 vector")
    chunks = metadata.get("chunks", [])
    if not chunks:
        raise ContractError("native prediction manifest has no chunks")
    for chunk in chunks:
        if set(chunk) != {"raw_point_ids", *fields}:
            raise ContractError(
                "prediction chunks must contain exactly raw IDs and the required fields"
            )
        raw = array_file(predictions_root, chunk["raw_point_ids"])
        if raw.dtype != np.dtype("int64") or raw.ndim != 1 or len(raw) == 0:
            raise ContractError("prediction raw IDs must be a non-empty int64 vector")
        values = {field: array_file(predictions_root, chunk[field]) for field in fields}
        for field in fields:
            shape = (len(raw),) if field == "pressure" else (len(raw), 3)
            if values[field].shape != shape:
                raise ContractError("prediction chunk field shape differs from its raw IDs")
            if require_float32 and values[field].dtype != np.dtype("float32"):
                raise ContractError("participant prediction fields must be float32")
        for start in range(0, len(raw), CHUNK_SIZE):
            current = raw[start : start + CHUNK_SIZE]
            locations = ids.searchsorted(current)
            if (
                np.any(locations >= count)
                or not np.array_equal(ids[locations], current)
                or len(np.unique(locations)) != len(locations)
                or np.any(seen[locations])
            ):
                raise ContractError(
                    "predictions contain an unknown, excluded, or duplicate raw point ID"
                )
            seen[locations] = 1
            for field in fields:
                value = np.asarray(values[field][start : start + CHUNK_SIZE], dtype=np.float64)
                if not np.all(np.isfinite(value)):
                    raise ContractError("native prediction contains non-finite values")
                mapped[field][locations] = value
    predicted_count = sum(
        int(np.count_nonzero(seen[start : start + CHUNK_SIZE]))
        for start in range(0, count, CHUNK_SIZE)
    )
    if predicted_count != count:
        raise ContractError(
            f"native {domain} prediction is incomplete: {predicted_count}/{count} points"
        )
    # Reduce in canonical point order, independently of the participant's chunk order.
    for start in range(0, count, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, count)
        weight = (
            np.asarray(weights[start:end], dtype=np.float64)
            if weights is not None
            else np.ones(end - start)
        )
        zone = None
        if coordinates is not None:
            # Same compact ranks as truth, never prediction order or renumbered VTU IDs.
            raw_rows = ids[start:end] if len(ids.excluded) else slice(start, end)
            zone = classify(domain, coordinates[raw_rows], body_frame)
        elif regions is not None:
            zone = regions[start:end]
            if np.any(zone > 3):
                raise ContractError("regional support includes an unknown region")
        for field in fields:
            pred, truth = mapped[field][start:end], truths[field][start:end]
            accumulators[field].add(pred, truth, weight)
            if domain == "surface":
                equal[field].add(pred, truth, np.ones(end - start))
            if zone is not None:
                for code in range(4):
                    selected = zone == code
                    region_accumulators[field][code].add(
                        pred[selected], truth[selected], weight[selected]
                    )
    statistics, metrics, regional = {}, {}, {}
    for field in fields:
        prefix = f"{domain}_{field}"
        scale = (
            support["reference"]["u_inf"] if field == "velocity" else support["reference"]["q_inf"]
        )
        metrics.update(accumulators[field].values(prefix, dimensional_scale=scale))
        statistics[prefix] = {
            "primary": accumulators[field].statistics(),
            "dimensional_scale": scale,
        }
        if domain == "surface":
            statistics[prefix]["equal_entity"] = equal[field].statistics()
            metrics[f"{prefix}_equal_entity_rel_l2"] = equal[field].values(
                prefix, dimensional_scale=scale
            )[f"{prefix}_rel_l2"]
        if coordinate_mode or regions is not None:
            regional[prefix] = [acc.statistics() for acc in region_accumulators[field]]
    coverage = {
        "expected_count": count,
        "predicted_count": count,
        "missing_count": 0,
        "duplicate_count": 0,
    }
    return (
        {"metrics": metrics, "statistics": statistics, "coverage": coverage, "regional": regional},
        mapped,
        truths,
        {
            "raw_point_ids": ids,
            "topology": topology,
            "volume_affine_error": volume_affine_error,
            "body_frame": body_frame,
        },
    )


def _stencil(
    field: np.ndarray, ids: np.ndarray | NativePointIDs, record: dict, root: Path
) -> np.ndarray:
    raw = array_file(root, record["raw_point_ids"])
    weights = array_file(root, record["weights"])
    offsets = array_file(root, record["offsets"])
    return _apply_stencil(field, ids, raw, weights, offsets)


def _apply_stencil(
    field: np.ndarray,
    ids: np.ndarray | NativePointIDs,
    raw: np.ndarray,
    weights: np.ndarray,
    offsets: np.ndarray,
) -> np.ndarray:
    if (
        raw.ndim != 1
        or weights.shape != raw.shape
        or offsets.ndim != 1
        or len(offsets) == 0
        or offsets[0] != 0
        or offsets[-1] != len(raw)
        or np.any(np.diff(offsets) < 1)
    ):
        raise ContractError("profile interpolation stencil is malformed")
    if isinstance(ids, NativePointIDs) and raw.dtype != np.dtype("int64"):
        raise ContractError("native profile stencil requires int64 raw point IDs")
    locations = ids.searchsorted(raw)
    if np.any(locations >= len(ids)) or not np.array_equal(ids[locations], raw):
        raise ContractError("profile stencil references unknown native points")
    output = []
    for start, end in zip(offsets[:-1], offsets[1:], strict=True):
        local_weights = weights[int(start) : int(end)]
        if not np.all(np.isfinite(local_weights)) or not math.isclose(
            float(np.sum(local_weights)), 1.0, rel_tol=1e-10, abs_tol=1e-10
        ):
            raise ContractError("profile interpolation weights must be finite and sum to one")
        values = field[locations[int(start) : int(end)]]
        output.append(
            np.sum(values * (local_weights[:, None] if values.ndim == 2 else local_weights), axis=0)
        )
    return np.asarray(output, dtype=np.float64)


def _loads(
    source: dict,
    root: Path,
    predictions: dict,
    truths: dict,
    reference: dict,
    *,
    topology: NativeSurfaceTopology | None = None,
) -> dict:
    if topology is None:
        points = array_file(root, source["points"])
        connectivity, offsets = (
            array_file(root, source["connectivity"]),
            array_file(root, source["offsets"]),
        )

    def batches():
        if topology is not None:
            yield from topology.triangle_batches(max_cells=100_000, max_fan_triangles=CHUNK_SIZE)
        else:
            for begin in range(0, len(offsets) - 1, 100_000):
                yield ordered_fan_triangle_ids(
                    connectivity,
                    offsets,
                    begin_cell=begin,
                    end_cell=min(begin + 100_000, len(offsets) - 1),
                    point_count=len(points),
                )

    results = {}
    for label, fields in (("prediction", predictions), ("truth", truths)):
        total = CompensatedIntegrals()
        for triangles in batches():
            scale = reference["q_inf"] / reference["q_ref"]
            total.add(
                integrate_triangle_batch(
                    triangle_points=(
                        points[triangles] if topology is None else topology.triangle_points(triangles)
                    ),
                    pressure_coefficient=fields["pressure"][triangles] * scale,
                    wall_shear_coefficient=fields["wall_shear"][triangles] * scale,
                    moment_reference=reference["moment_reference"],
                )
            )
        document = coefficient_document(
            total.finalize(),
            reference_area=reference["area_ref"],
            reference_length=reference["chord_ref"],
            alpha_rad=math.radians(reference["aoa_degrees"]),
        )
        results[label] = {
            "Cd": document["force"]["total"]["cd"],
            "Cl": document["force"]["total"]["cl"],
            "CmPitch": document["moment_exact_degree2"]["total"]["cm_body_y"],
        }
    return results


def evaluate_case(
    entry_root: Path,
    support_root: Path | None,
    case_id: str,
    scope: str,
    output: Path,
    *,
    demonstration: bool = False,
    scratch_root: Path | None = None,
    rebuilt: RebuiltProfiles | None = None,
    native_input: NativeCaseInput | None = None,
    explicit_recipe: ExplicitReferenceRecipe | None = None,
    support_identity: str | None = None,
) -> dict[str, Any]:
    """Score one case from prepared support or manifest-bound evaluator VTUs.

    Either scope can omit prepared support when all its published sidecars and
    rebuilt compact support are supplied. Other combinations retain the prepared
    index gate and fallbacks. No entry/resume or release activation is implied.
    """
    domains = scope_domains(scope)
    if demonstration == (rebuilt is not None):
        raise ContractError(
            "native evaluation requires rebuilt profile support; demos use synthetic support"
        )
    standalone = support_root is None
    if standalone:
        if (
            rebuilt is None
            or native_input is None
            or native_input.surface_dual_area is None
            or native_input.surface_cp_payload is None
        ):
            raise ContractError(
                "omitting prepared support requires pinned dual area, Cp and rebuilt compact support"
            )
        if "volume" in domains and native_input.volume_velocity_payload is None:
            raise ContractError(
                "omitting prepared volume support requires the published velocity stencil"
            )
        support, root = {domain: {} for domain in domains}, None
    else:
        support, root = open_case_support(
            support_root, case_id, demonstration=demonstration, support_identity=support_identity
        )
    tc4_case = None if demonstration else case_identities("native").get(case_id)
    if not demonstration and tc4_case is None:
        raise ContractError("case is not in the pinned TC4 native contract")
    bound = (
        bind_native_case(
            native_input,
            case_id,
            domains,
            None if standalone else support["reference"],
            tc4_case=tc4_case,
            explicit_recipe=explicit_recipe,
        )
        if native_input is not None
        else None
    )
    if standalone:
        assert bound is not None
        support["reference"] = bound.reference
    # Reference recipe disclosure. Legacy runs (no recipe) produce no disclosure
    # keys, so legacy case.json bytes are unchanged.
    recipe_disclosure = None
    csv_override_disclosure = None
    if bound is not None and bound.reference_recipe_disclosure is not None:
        recipe_disclosure = bound.reference_recipe_disclosure
        csv_override_disclosure = {
            "overridden_by": bound.reference_recipe_disclosure["overridden_by"],
            "overridden_keys": bound.reference_recipe_disclosure["overridden_keys"],
            "relative_differences": bound.reference_recipe_disclosure["relative_differences"],
            "csv_derived_reference": bound.csv_derived_reference,
            "reference_csv_sha256": bound.reference_csv_sha256,
            "scientific_approval_claimed": False,
        }
    elif bound is None and explicit_recipe is not None and not standalone:
        recipe_disclosure, csv_override_disclosure = prepared_recipe_disclosure(
            case_id, root, support, explicit_recipe
        )
    dual = bound.dual_area if bound is not None else None
    cp_pin = bound.cp_payload if bound is not None else None
    velocity_pin = bound.volume_velocity if bound is not None else None
    surface_weights = dual.load(max_read_rows=CHUNK_SIZE) if dual is not None else None

    def load_profiles():
        if rebuilt is None:
            profile_path = root / safe_relative_path(support["profiles"]["path"])
            profile_support, profile_digest = load_compact_support_npz(profile_path)
        elif cp_pin is None and velocity_pin is None:
            profile_support, profile_digest = rebuilt.case(case_id)
        else:
            sources = {"reference_csv": bound.reference_csv_sha256}
            if cp_pin is not None:
                sources["cp_stencil_payload"] = cp_pin.sha256
            if velocity_pin is not None:
                sources["velocity_stencil_record"] = velocity_pin.descriptor_sha256
            profile_support, profile_digest = rebuilt.case(case_id, expected_sources=sources)
        if (not standalone and profile_digest != support["profiles"]["sha256"]) or (
            bound is not None
            and bound.compact_support_sha256 is not None
            and profile_digest != bound.compact_support_sha256
        ):
            raise ContractError("native stencils are bound to a different compact profile artifact")
        return profile_support, profile_digest

    composed_cp = volume_stencil = None
    if cp_pin is not None or velocity_pin is not None:
        profile_support, profile_digest = load_profiles()
        if cp_pin is not None:
            composed_cp = cp_pin.compose(profile_support)
        if velocity_pin is not None:
            volume_stencil = velocity_pin.compose(
                profile_support, bound.sources["volume"].excluded_raw_ids
            )
    case = {"case_id": case_id, "metric_values": {}, "field_statistics": {}, "coverage": {}}
    if recipe_disclosure is not None:
        case["reference_recipe"] = recipe_disclosure
    if csv_override_disclosure is not None:
        case["csv_uRef_override"] = csv_override_disclosure
    output.mkdir(parents=True, exist_ok=False)
    try:
        with tempfile.TemporaryDirectory(prefix="hlpw6-native-", dir=scratch_root) as directory:
            scratch = Path(directory)
            domain_outputs = {}
            regions = {}
            body_frame = None
            for domain in domains:
                expected = None if tc4_case is None else tc4_case[domain]["expected_count"]
                summary, mapped, truths, identifiers = _domain(
                    support,
                    root,
                    entry_root / "cases" / case_id / domain,
                    domain,
                    scratch,
                    expected_count=expected,
                    native_source=None if bound is None else bound.sources[domain],
                    surface_weights=surface_weights if domain == "surface" else None,
                    volume_stencil=volume_stencil if domain == "volume" else None,
                    require_float32=support_identity is not None,
                    body_frame=body_frame,
                )
                body_frame = identifiers["body_frame"]
                case["metric_values"].update(summary["metrics"])
                case["field_statistics"].update(summary["statistics"])
                case["coverage"][domain] = summary["coverage"]
                regions.update(summary["regional"])
                domain_outputs[domain] = (mapped, truths, identifiers)
            mapped, truths, identifiers = domain_outputs["surface"]
            topology = identifiers["topology"]
            if topology is not None:
                case["native_surface_geometry_sha256"] = topology.geometry_sha256
            forces = _loads(
                support["surface"], root, mapped, truths, support["reference"], topology=topology
            )
            case["forces"] = forces
            for coefficient, key in (
                ("Cd", "c_drag_mae"),
                ("Cl", "c_lift_mae"),
                ("CmPitch", "c_pitch_mae"),
            ):
                case["metric_values"][key] = abs(
                    forces["prediction"][coefficient] - forces["truth"][coefficient]
                )
            if composed_cp is None:
                if volume_stencil is None:
                    profile_support, profile_digest = load_profiles()
                cp = _stencil(
                    mapped["pressure"], identifiers["raw_point_ids"], support["cp_stencil"], root
                )
            else:
                cp = _apply_stencil(mapped["pressure"], identifiers["raw_point_ids"], *composed_cp)
            if dual is not None or cp_pin is not None:
                case["native_surface_sidecars"] = {}
                if dual is not None:
                    case["native_surface_sidecars"]["dual_area_sha256"] = dual.sha256
                if cp_pin is not None:
                    case["native_surface_sidecars"].update(
                        cp_descriptor_sha256=cp_pin.descriptor_sha256,
                        cp_payload_sha256=cp_pin.sha256,
                        compact_support_sha256=profile_digest,
                    )
            velocity = None
            if scope == "surface_and_volume":
                mapped, _, identifiers = domain_outputs["volume"]
                if volume_stencil is None:
                    vector = _stencil(
                        mapped["velocity"],
                        identifiers["raw_point_ids"],
                        support["velocity_stencil"],
                        root,
                    )
                    velocity = np.full(4005, np.nan, dtype=np.float64)
                    velocity[profile_support["velocity_valid_mask"]] = np.linalg.norm(
                        vector, axis=1
                    )
                else:
                    velocity = volume_stencil.speed(
                        mapped["velocity"], identifiers["raw_point_ids"]
                    )
                    case["native_volume_sidecars"] = dict(
                        geometry_sha256_pin=velocity_pin.geometry.geometry_sha256,
                        velocity_descriptor_sha256=velocity_pin.descriptor_sha256,
                        velocity_payload_sha256=velocity_pin.sha256,
                        compact_support_sha256=profile_digest,
                        affine_max_error_in=identifiers["volume_affine_error"],
                        valid_counts_by_station=volume_stencil.valid_counts,
                    )
            payload, metadata, metrics = encode_profiles(cp, velocity, profile_support, scope)
            case["metric_values"].update(metrics)
            if regions:
                case["regional_statistics"] = regions
            if body_frame is not None:
                case["regional_definition_id"] = DEFINITION_ID
            case["profile_metadata"] = metadata
            (output / "profiles.npz").write_bytes(payload)
            case["profile_sha256"] = sha256_bytes(payload)
            write_json(output / "case.json", case, exclusive=True)
            return case
    except BaseException:
        shutil.rmtree(output)
        raise


def evaluate_native_case(
    predictions_root: Path,
    case_id: str,
    scope: str,
    output: Path,
    *,
    native_input: NativeCaseInput,
    rebuilt: RebuiltProfiles,
    scratch_root: Path | None = None,
    explicit_recipe: ExplicitReferenceRecipe | None = None,
) -> dict[str, Any]:
    """CLI-reachable standalone direct re-scorer.

    Reproduction requires only the pinned library, the pinned native inputs, the pinned
    rebuilt compact support, and (when used) the SHA-pinned explicit recipe JSON — no script
    composition and no patching. The real activation gate require_native_release is enforced
    for every run and is never patched; with contract/native-support-release.json absent
    this entry fails closed.
    """
    require_native_release()
    return evaluate_case(
        predictions_root,
        None,
        case_id,
        scope,
        output,
        scratch_root=scratch_root,
        rebuilt=rebuilt,
        native_input=native_input,
        explicit_recipe=explicit_recipe,
    )


def _entry_inputs(entry, root, release, identity, explicit_recipe, *, only_case=None):
    """Verify release pins before even an entirely cached evaluation can proceed."""
    index_path = root / "index.json"
    index = read_json(index_path)
    digest = sha256_file(index_path)
    if index.get("schema") != "hlpw6-native-support-index-v1" or (
        index.get("demonstration", False) is not (release is None)
    ):
        raise ContractError("support index is incompatible with this evaluation")
    if release is None:
        if identity is not None or explicit_recipe is not None:
            raise ContractError("demonstrations cannot use workshop support or reference recipes")
        return digest, None, None, {}
    _confirm_support_index(release, identity, digest)
    if "support_index_sha256_map" not in release:
        if explicit_recipe is not None or identity is not None:
            raise ContractError("explicit scoring requires a release-pinned support identity")
        return digest, None, None, {}
    pins = verified_entry_support(release, entry, identity)
    bundle_path = root / "truth-bundle.json"
    if bundle_path.is_symlink() or sha256_file(bundle_path) != pins["truth_bundle_manifest_sha256"]:
        raise ContractError("truth bundle manifest differs from the release")
    bundle = read_json(bundle_path)
    if (bundle.get("support_identity") != identity or bundle.get("index_sha256") != digest
            or bundle.get("recipe_sha256") != pins["recipe_sha256"]):
        raise ContractError("truth bundle does not bind this index and recipe")
    recipe = load_explicit_recipe(root / "recipe.json", pins["recipe_sha256"])
    if explicit_recipe is not None and explicit_recipe != recipe:
        raise ContractError("explicit recipe differs from the release recipe")
    cases = entry["test_case_ids"]
    records = index["cases"]
    if set(records) != set(cases):
        raise ContractError("support index must cover exactly the selected test cases")
    provider = index.get("provider")
    if provider not in ("direct_vtu", "prepared") or pins.get("provider") != provider:
        raise ContractError("scoring support provider differs from the release")
    if only_case is not None and only_case not in cases:
        raise ContractError("selected case does not belong to this split")
    inputs = {}
    for cid in cases if only_case is None else [only_case]:
        case_path = root / "cases" / cid / "case.json"
        if case_path.is_symlink() or sha256_file(case_path) != records[cid]["sha256"]:
            raise ContractError(f"case support differs from its release index: {cid}")
        case = read_json(case_path)
        if case.get("case_id") != cid or case.get("schema") != "hlpw6-native-case-support-v1":
            raise ContractError(f"case support identity differs: {cid}")
        for domain in scope_domains(entry["prediction_scope"]):
            if not _coordinate_regions(case, domain, direct=provider == "direct_vtu") and (
                "region_ids" not in case[domain]
            ):
                raise ContractError(f"missing regional support: {cid}/{domain}")
        if provider == "direct_vtu":
            inputs[cid] = participant_native_input(root, cid, entry["prediction_scope"], records[cid])
    return digest, pins["truth_bundle_manifest_sha256"], recipe, inputs


def _case_checkpoint(directory: Path, binding_sha256: str) -> dict[str, str]:
    return {
        "evaluation_sha256": binding_sha256,
        "case_sha256": sha256_file(directory / "case.json"),
        "profile_sha256": sha256_file(directory / "profiles.npz"),
    }


def evaluate_entry(
    entry_root: Path,
    support_root: Path,
    output: Path,
    *,
    resume: bool = False,
    demonstration: bool = False,
    scratch_root: Path | None = None,
    rebuilt: RebuiltProfiles | None = None,
    explicit_recipe: ExplicitReferenceRecipe | None = None,
    support_identity: str | None = None,
) -> dict[str, Any]:
    entry = load_entry(entry_root)
    release = None if demonstration else require_native_release()
    if demonstration == (rebuilt is not None):
        raise ContractError("native evaluation requires rebuilt profile support; demos use synthetic support")
    if output.is_symlink() or (output.exists() and not resume):
        raise ContractError("output already exists; use --resume for the same entry and support")
    if output.exists() and not (output / "evaluation.json").is_file():
        raise ContractError("cannot resume without an evaluation binding")
    index_sha, truth_sha, explicit_recipe, native_inputs = _entry_inputs(
        entry, support_root, release, support_identity, explicit_recipe
    )
    # Rehash the complete declared prediction set before allowing cached cases.
    prediction_hashes = {}
    for case_id in entry["test_case_ids"]:
        for domain in scope_domains(entry["prediction_scope"]):
            root = entry_root / "cases" / case_id / domain
            manifest = read_json(root / "manifest.json")
            for chunk in manifest["chunks"]:
                for field, descriptor in chunk.items():
                    if truth_sha and field != "raw_point_ids" and descriptor["dtype"] != "float32":
                        raise ContractError("participant prediction fields must be float32")
                    if resume:
                        array_file(root, descriptor)  # fresh runs check each array in _domain
            prediction_hashes[f"{case_id}/{domain}"] = sha256_file(root / "manifest.json")
    binding = {
        "entry_sha256": sha256_bytes(canonical_json_bytes(entry)),
        "support_index_sha256": index_sha,
        "support_identity": support_identity,
        "prediction_manifests": prediction_hashes,
        "demonstration": demonstration,
        "profile_support_manifest_sha256": rebuilt.manifest_sha256 if rebuilt else None,
        "explicit_recipe_sha256": (
            explicit_recipe.recipe_sha256 if explicit_recipe is not None else None
        ),
        "evaluator_identity": {
            "version": EVALUATOR_VERSION,
            "contract_sha256": contract_identity(),
        },
        "truth_bundle_manifest_sha256": truth_sha,
        "environment_identity": _environment_identity(),
        "declared_scope": entry["prediction_scope"],
        "precision_policy": PRECISION_POLICY_IDENTITY if truth_sha else "legacy-floating-point",
    }
    if (output / "evaluation.json").exists():
        if read_json(output / "evaluation.json") != binding:
            raise ContractError("resume entry or support differs from the original evaluation")
    else:
        write_json(output / "evaluation.json", binding, exclusive=True)
    binding_sha = sha256_bytes(canonical_json_bytes(binding))
    cases, profiles = [], []
    working = output / "working"
    working.mkdir(exist_ok=True)
    if working.is_symlink():
        raise ContractError("working directory cannot be a symlink")
    for case_id in entry["test_case_ids"]:
        directory = working / case_id
        if resume and directory.exists():
            if directory.is_symlink() or (directory / "profiles.npz").is_symlink():
                raise ContractError("invalid case checkpoint path")
            expected = read_json(directory / "checkpoint.json")
            case = read_json(directory / "case.json")
            if (expected != _case_checkpoint(directory, binding_sha)
                    or case["case_id"] != case_id
                    or case["profile_sha256"] != expected["profile_sha256"]):
                raise ContractError("resumed case or profile checksum differs")
        else:
            # Publish a case and its checkpoint together. An interrupted run leaves no
            # half-written case directory that could be mistaken for a complete result.
            with tempfile.TemporaryDirectory(dir=working, prefix=".building-") as temp:
                stage = Path(temp) / case_id
                case = evaluate_case(
                    entry_root,
                    support_root,
                    case_id,
                    entry["prediction_scope"],
                    stage,
                    demonstration=demonstration,
                    scratch_root=scratch_root,
                    rebuilt=rebuilt,
                    native_input=native_inputs.get(case_id),
                    explicit_recipe=explicit_recipe,
                    support_identity=support_identity,
                )
                write_json(stage / "checkpoint.json", _case_checkpoint(stage, binding_sha), exclusive=True)
                stage.rename(directory)
        destination = output / "profiles/cases" / (case_id + ".npz")
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(directory / "profiles.npz", destination)
        profiles.append(
            {
                "case_id": case_id,
                "path": destination.relative_to(output).as_posix(),
                "sha256": case["profile_sha256"],
                **case["profile_metadata"],
            }
        )
        cases.append(case)
    result = result_document(
        entry, cases, evaluation_kind="demonstration" if demonstration else "native_predictions"
    )
    regional = aggregate_regions(cases, entry["prediction_scope"])
    result["has_regional_diagnostics"] = regional is not None
    if rebuilt is not None:
        result["profile_support_manifest_sha256"] = rebuilt.manifest_sha256
    write_json(output / "entry.json", entry)
    write_json(
        output / "metrics/cases.json", {"schema": "hlpw6-aiml-case-metrics-v1", "cases": cases}
    )
    write_json(
        output / "profiles/index.json",
        {
            "schema": "hlpw6-aiml-profile-index-v1",
            "prediction_scope": entry["prediction_scope"],
            "cases": profiles,
        },
    )
    if regional is not None:
        write_json(output / "regional-diagnostics.json", regional)
    write_json(output / "result.json", result)
    return result
