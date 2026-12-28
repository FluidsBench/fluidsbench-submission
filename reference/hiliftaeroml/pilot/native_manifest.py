"""Bind local VTU paths to evaluator-supplied, independently pinned case metadata."""

from __future__ import annotations

import ast
import csv
import io
import math
import re
import stat
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .contracts import CASE_PATTERN, ContractError, scope_domains
from .jsonio import JsonContractError, read_json_bytes, sha256_bytes
from .native_source import NativeVTUSource
from .native_surface_sidecars import CpPayloadPin, DualAreaPin
from .native_topology import SurfaceTopologyPin
from .native_velocity_sidecar import VolumeVelocityPin

SCHEMA = "hlpw6-local-native-vtu-case-v1"
NORMALIZATION_SCHEMA = "hiliftaeroml-public-reference-normalization-reconstruction-v1"
# The explicit reference recipe is a separate
# SHA-pinned JSON input; the legacy CSV-derived path is unchanged when no recipe is supplied.
EXPLICIT_RECIPE_SCHEMA = "hlpw6-explicit-reference-recipe-v1"
_METADATA_LIMIT = 1024 * 1024


@dataclass(frozen=True)
class NativeCaseInput:
    """Evaluator-local paths and an out-of-band manifest digest, never participant input."""

    manifest: Path
    manifest_sha256: str
    normalization: Path
    reference_csv: Path
    members: Mapping[str, Path]
    volume_exclusions: Path | None = None
    surface_cp_descriptor: Path | None = None
    surface_dual_area: Path | None = None
    surface_cp_payload: Path | None = None
    volume_velocity_descriptor: Path | None = None
    volume_velocity_payload: Path | None = None
    # Explicit recipe input: separate SHA-pinned JSON, optional. Defaults
    # preserve every existing constructor and the legacy CSV-derived path byte-identically.
    explicit_recipe: Path | None = None
    explicit_recipe_sha256: str | None = None


@dataclass(frozen=True)
class ExplicitReferenceRecipe:
    """Loaded and validated SHA-pinned explicit reference recipe."""

    label: str
    u_inf: float
    q_inf: float
    p_inf: float
    rho_inf: float
    disclosure: dict
    recipe_sha256: str


@dataclass(frozen=True)
class BoundNativeCase:
    sources: dict[str, NativeVTUSource]
    reference: dict
    reference_csv_sha256: str
    dual_area: DualAreaPin | None
    cp_payload: CpPayloadPin | None
    compact_support_sha256: str | None
    volume_velocity: VolumeVelocityPin | None
    # Explicit-mode disclosure: None on the legacy path, so legacy
    # constructors and outputs remain byte-identical.
    csv_derived_reference: dict | None = None
    reference_recipe_disclosure: dict | None = None


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)


def _keys(value, expected: set[str], label: str) -> None:
    _require(isinstance(value, dict) and set(value) == expected, f"invalid {label} fields")


def _digest(value, label: str) -> str:
    _require(
        isinstance(value, str) and bool(re.fullmatch(r"[0-9a-f]{64}", value)),
        f"invalid {label} SHA-256 pin",
    )
    return value


def _pinned_bytes(path: Path, digest: str, label: str) -> bytes:
    _digest(digest, label)
    try:
        with path.open("rb") as stream:
            data = stream.read(_METADATA_LIMIT + 1)
    except OSError as exc:
        raise ContractError(f"cannot read pinned {label}: {path}") from exc
    _require(len(data) <= _METADATA_LIMIT, f"pinned {label} exceeds metadata size limit")
    _require(sha256_bytes(data) == digest, f"{label} differs from its pinned SHA-256")
    return data


def _object(data: bytes, label: str) -> dict:
    try:
        return read_json_bytes(data)
    except JsonContractError as exc:
        raise ContractError(f"invalid pinned {label}: {exc}") from exc


def _number(value, *, positive: bool = False) -> float:
    if isinstance(value, bool):
        raise ValueError("boolean is not a reference scalar")
    result = float(value)
    if not math.isfinite(result) or (positive and result <= 0):
        raise ValueError("invalid reference scalar")
    return result


def reference_from_pinned_bytes(case_id: str, normalization: bytes, reference_csv: bytes) -> dict:
    """Use the bundled prepared-control recipe, including its float32 rounding points."""
    recipe = _object(normalization, "normalization recipe")
    _require(recipe.get("schema") == NORMALIZATION_SCHEMA, "unknown normalization recipe schema")
    try:
        (row,) = csv.DictReader(io.StringIO(reference_csv.decode("utf-8"), newline=""), strict=True)
        alpha = _number(row["alphaRef"])
        speed = _number(row["uRef"], positive=True)
        _require(alpha == _number(case_id.rsplit("_", 1)[1]), "reference CSV AoA differs from case")
        radians = math.radians(alpha)
        velocity = np.array(
            [speed * math.cos(radians), 0, speed * math.sin(radians)], dtype=np.float32
        )
        magnitude = _number(math.sqrt(sum(float(x) ** 2 for x in velocity)), positive=True)
        pressure = _number(np.float32(_number(recipe["p_inf"])))
        density = _number(np.float32(_number(recipe["rho_inf"], positive=True)), positive=True)
        q_inf = _number(0.5 * density * magnitude**2, positive=True)
        q_ref = _number(row["qRef"], positive=True)
        tolerance = _number(recipe["maximum_qinf_qref_relative_difference"])
        _require(
            0 <= tolerance <= 0.001 and abs(q_inf / q_ref - 1) <= tolerance,
            "normalization q_inf differs from reference qRef",
        )
        moment = ast.literal_eval(row["forcesCoR"])
        if not isinstance(moment, (tuple, list)) or len(moment) != 3:
            raise ValueError("moment reference must be a three-vector")
        return dict(
            p_inf=pressure,
            q_inf=q_inf,
            u_inf=magnitude,
            q_ref=q_ref,
            area_ref=_number(row["areaRef"], positive=True),
            chord_ref=_number(row["chordRef"], positive=True),
            aoa_degrees=alpha,
            moment_reference=[_number(x) for x in moment],
        )
    except ContractError:
        raise
    except (
        KeyError,
        IndexError,
        ValueError,
        TypeError,
        SyntaxError,
        OverflowError,
        csv.Error,
    ) as exc:
        raise ContractError("invalid pinned normalization or case reference CSV") from exc


def load_explicit_recipe(path: Path, sha256: str) -> ExplicitReferenceRecipe:
    """Load and validate a SHA-pinned explicit reference recipe.

    Read through the existing _pinned_bytes SHA-256 enforcement (1 MiB metadata limit).
    The dynamic pressure must agree exactly with 0.5 * rho_inf * u_inf**2 in float64.
    """
    data = _pinned_bytes(path, sha256, "explicit reference recipe")
    document = _object(data, "explicit reference recipe")
    _require(
        document.get("schema") == EXPLICIT_RECIPE_SCHEMA,
        "unknown explicit reference recipe schema",
    )
    try:
        label = document["label"]
        u_inf = _number(document["u_inf"], positive=True)
        q_inf = _number(document["q_inf"], positive=True)
        p_inf = _number(document["p_inf"])
        rho_inf = _number(document["rho_inf"], positive=True)
    except (KeyError, TypeError, ValueError) as exc:
        raise ContractError("invalid pinned explicit reference recipe") from exc
    _require(isinstance(label, str) and bool(label), "invalid explicit recipe label")
    disclosure = document.get("disclosure")
    _require(isinstance(disclosure, dict), "explicit recipe requires a disclosure block")
    _require(
        disclosure.get("scientific_approval_claimed") is False,
        "explicit recipe disclosure must record scientific_approval_claimed: false",
    )
    _require(
        q_inf == 0.5 * rho_inf * u_inf**2,
        "explicit recipe q_inf is inconsistent with 0.5 * rho_inf * u_inf**2",
    )
    return ExplicitReferenceRecipe(
        label=label,
        u_inf=u_inf,
        q_inf=q_inf,
        p_inf=p_inf,
        rho_inf=rho_inf,
        disclosure=disclosure,
        recipe_sha256=sha256_bytes(data),
    )


def reference_from_explicit_recipe(
    case_id: str,
    normalization: bytes,
    reference_csv: bytes,
    recipe: ExplicitReferenceRecipe,
) -> tuple[dict, dict]:
    """Derive the reference from a SHA-pinned explicit recipe.

    Retains the normalization schema lock, the CSV AoA/qRef gates, and the legacy CSV
    derivation (computed via the unchanged reference_from_pinned_bytes and recorded as
    disclosure, never silently dropped). Returns (merged_reference, disclosure): the merged
    reference keeps the exact eight-key shape with u_inf/q_inf/p_inf from the explicit
    recipe and the remaining keys from the pinned CSV, so _reference_matches key-set
    equality against prepared support is preserved with the explicit target.
    """
    csv_derived = reference_from_pinned_bytes(case_id, normalization, reference_csv)
    merged = dict(csv_derived)
    merged["u_inf"] = recipe.u_inf
    merged["q_inf"] = recipe.q_inf
    merged["p_inf"] = recipe.p_inf
    overridden = [key for key in ("u_inf", "q_inf", "p_inf") if merged[key] != csv_derived[key]]
    relative = {
        key: abs(merged[key] - csv_derived[key]) / abs(csv_derived[key])
        for key in overridden
        if csv_derived[key] != 0
    }
    disclosure = {
        "schema": EXPLICIT_RECIPE_SCHEMA,
        "label": recipe.label,
        "recipe_sha256": recipe.recipe_sha256,
        "overridden_by": recipe.disclosure.get("overridden_by"),
        "overridden_keys": overridden,
        "relative_differences": relative,
        "csv_derived_reference": csv_derived,
        "recipe_disclosure": recipe.disclosure,
        "scientific_approval_claimed": False,
    }
    return merged, disclosure


def _reference_matches(support: dict, derived: dict) -> bool:
    if not isinstance(support, dict) or set(support) != set(derived):
        return False
    for key, value in derived.items():
        actual = support[key]
        if isinstance(value, list):
            if not isinstance(actual, list) or len(actual) != len(value):
                return False
            if any(
                type(a) not in (int, float) or a != b for a, b in zip(actual, value, strict=True)
            ):
                return False
        elif type(actual) not in (int, float) or actual != value:
            return False
    return True


def _support_path(path: Path, *, directory: bool = False) -> Path:
    """Check one component of the fixed support layout without following links."""
    try:
        mode = path.lstat().st_mode
    except OSError as exc:
        raise ContractError(f"cannot access support path: {path}") from exc
    expected = "directory" if directory else "regular file"
    _require(
        stat.S_ISDIR(mode) if directory else stat.S_ISREG(mode),
        f"support path must be a non-symlink {expected}: {path}",
    )
    return path


def _check_support_root(root: Path, case_id: str) -> None:
    _require(
        isinstance(case_id, str) and CASE_PATTERN.fullmatch(case_id) is not None,
        "invalid support case ID",
    )
    for parent in reversed(root.parents):
        _support_path(parent, directory=True)
    _support_path(root, directory=True)


def participant_native_input(
    root: Path, case_id: str, scope: str, record: dict
) -> NativeCaseInput:
    """Resolve required participant files; bind_native_case validates the manifest contents."""
    domains = scope_domains(scope)
    _check_support_root(root, case_id)
    _require(isinstance(record, dict), "invalid native support index record")
    pin = _digest(record.get("native_manifest_sha256"), "native case manifest")
    cases = _support_path(root / "cases", directory=True)
    folder = _support_path(cases / case_id, directory=True)
    manifest = _support_path(folder / "native-case.json")
    _pinned_bytes(manifest, pin, "native case manifest")

    members = {"surface": _support_path(folder / f"boundary_{case_id}.vtu")}
    cp = _support_path(folder / "surface-cp", directory=True)
    cp_stem = cp / f"native_cp_cut_stencil_{case_id}"
    exclusions = velocity_descriptor = velocity_payload = None
    if "volume" in domains:
        members["volume"] = _support_path(folder / f"volume_{case_id}.vtu")
        exclusions = _support_path(folder / "volume-zero-fill-witness.json")
        velocity = _support_path(folder / "volume-velocity", directory=True)
        velocity_stem = velocity / f"native_velocity_profile_stencil_{case_id}"
        velocity_descriptor = _support_path(velocity_stem.with_suffix(".json"))
        velocity_payload = _support_path(velocity_stem.with_suffix(".npz"))

    return NativeCaseInput(
        manifest=manifest,
        manifest_sha256=pin,
        normalization=_support_path(root / "normalization.json"),
        reference_csv=_support_path(folder / f"ref_values_{case_id}.csv"),
        members=members,
        volume_exclusions=exclusions,
        surface_cp_descriptor=_support_path(cp_stem.with_suffix(".json")),
        surface_dual_area=_support_path(folder / f"boundary_dual_area_{case_id}.npy"),
        surface_cp_payload=_support_path(cp_stem.with_suffix(".npz")),
        volume_velocity_descriptor=velocity_descriptor,
        volume_velocity_payload=velocity_payload,
    )


def prepared_recipe_disclosure(
    case_id: str, root: Path, support: dict, recipe: ExplicitReferenceRecipe
) -> tuple[dict, dict]:
    """Return evaluate_case's reference_recipe and csv_uRef_override for a pinned case."""
    _check_support_root(root, case_id)
    _require(isinstance(support, dict), "invalid prepared support")
    _require(support.get("case_id", case_id) == case_id, "prepared support case identity differs")
    csv_pin = support.get("reference_csv_sha256")
    reference, disclosure = reference_from_explicit_recipe(
        case_id,
        _pinned_bytes(
            _support_path(root / "normalization.json"),
            support.get("normalization_sha256"),
            "normalization recipe",
        ),
        _pinned_bytes(_support_path(root / f"ref_values_{case_id}.csv"), csv_pin, "reference CSV"),
        recipe,
    )
    _require(
        _reference_matches(support.get("reference"), reference),
        "prepared reference differs from the pinned CSV, normalization and explicit recipe",
    )
    return disclosure, {
        "overridden_by": disclosure["overridden_by"],
        "overridden_keys": disclosure["overridden_keys"],
        "relative_differences": disclosure["relative_differences"],
        "csv_derived_reference": disclosure["csv_derived_reference"],
        "reference_csv_sha256": csv_pin,
        "scientific_approval_claimed": False,
    }


def _exclusions(
    path: Path, pin: str, case_id: str, raw_count: int, tc4_volume: dict | None
) -> tuple[int, ...]:
    row = _object(_pinned_bytes(path, pin, "volume exclusion record"), "volume exclusion record")
    _require(
        row.get("case_id") == case_id
        and type(row.get("raw_point_count")) is int
        and row["raw_point_count"] == raw_count,
        "volume exclusion record case or raw count differs",
    )
    values = row.get("zero_fill_raw_point_ids")
    _require(
        isinstance(values, list)
        and type(row.get("zero_fill_point_count")) is int
        and row["zero_fill_point_count"] == len(values) < raw_count,
        "invalid volume exclusion count",
    )
    _require(
        all(type(i) is int and 0 <= i < raw_count for i in values)
        and all(a < b for a, b in zip(values, values[1:])),
        "volume exclusions must be ordered unique integer raw IDs in bounds",
    )
    digest = sha256_bytes(np.asarray(values, dtype="<i8").tobytes())
    _require(
        digest == _digest(row.get("zero_fill_raw_ids_sha256"), "exclusion raw IDs"),
        "volume exclusion raw IDs differ from their SHA-256",
    )
    if tc4_volume is not None:
        _require(
            digest == tc4_volume["excluded_raw_ids_sha256"]
            and raw_count - len(values) == tc4_volume["expected_count"],
            "volume exclusions differ from the TC4 case contract",
        )
    return tuple(values)


def bind_native_case(
    source: NativeCaseInput,
    case_id: str,
    domains: tuple[str, ...],
    support_reference: dict | None,
    *,
    tc4_case: dict | None,
    explicit_recipe: ExplicitReferenceRecipe | None = None,
) -> BoundNativeCase:
    manifest = _object(
        _pinned_bytes(source.manifest, source.manifest_sha256, "native case manifest"),
        "native case manifest",
    )
    _keys(
        manifest,
        {"schema", "case_id", "normalization_sha256", "reference_csv_sha256", "domains"},
        "native case manifest",
    )
    _require(
        manifest["schema"] == SCHEMA and manifest["case_id"] == case_id,
        "native case manifest schema or case identity differs",
    )
    _keys(manifest["domains"], set(domains), "native case scope domains")
    _require(
        set(source.members) == set(domains),
        "local native member paths differ from requested scope domains",
    )
    _require(
        ("volume" in domains) == (source.volume_exclusions is not None),
        "exactly the volume scope requires a local exclusion record",
    )
    _require(
        "surface" in domains
        or all(
            path is None
            for path in (
                source.surface_cp_descriptor,
                source.surface_dual_area,
                source.surface_cp_payload,
            )
        ),
        "published surface sidecars require a surface member",
    )
    _require(
        source.surface_cp_payload is None or source.surface_cp_descriptor is not None,
        "published Cp payload requires its pinned descriptor and native topology",
    )
    _require(
        (source.volume_velocity_descriptor is None) == (source.volume_velocity_payload is None)
        and (source.volume_velocity_payload is None or "volume" in domains),
        "published velocity descriptor and payload must be supplied together for the volume domain",
    )
    # Explicit recipe resolution, fail-closed. With no recipe supplied the
    # legacy path below is byte-identical to the baseline (same derivation, same gate target).
    _require(
        source.explicit_recipe is None or source.explicit_recipe_sha256 is not None,
        "explicit recipe path requires its pinned SHA-256",
    )
    if explicit_recipe is not None and source.explicit_recipe is not None:
        _require(
            source.explicit_recipe_sha256 == explicit_recipe.recipe_sha256,
            "explicit recipe pin differs between case input and API parameter",
        )
    if explicit_recipe is None and source.explicit_recipe is not None:
        explicit_recipe = load_explicit_recipe(
            source.explicit_recipe, source.explicit_recipe_sha256
        )
    if explicit_recipe is None:
        reference = reference_from_pinned_bytes(
            case_id,
            _pinned_bytes(
                source.normalization, manifest["normalization_sha256"], "normalization recipe"
            ),
            _pinned_bytes(source.reference_csv, manifest["reference_csv_sha256"], "reference CSV"),
        )
        csv_derived_reference = None
        reference_recipe_disclosure = None
    else:
        reference, reference_recipe_disclosure = reference_from_explicit_recipe(
            case_id,
            _pinned_bytes(
                source.normalization, manifest["normalization_sha256"], "normalization recipe"
            ),
            _pinned_bytes(source.reference_csv, manifest["reference_csv_sha256"], "reference CSV"),
            explicit_recipe,
        )
        csv_derived_reference = reference_recipe_disclosure["csv_derived_reference"]
    _require(
        support_reference is None or _reference_matches(support_reference, reference),
        "prepared reference differs from the pinned native normalization and reference CSV",
    )
    bound = {}
    dual_area = cp_payload = compact_sha = volume_velocity = None
    for domain in (item for item in ("surface", "volume") if item in domains):
        pin = manifest["domains"][domain]
        fields = {"domain", "size_bytes", "native_point_count", "content_sha256"}
        topology_pin = cp_record = None
        if domain == "volume":
            fields.add("exclusions_sha256")
            if source.volume_velocity_payload is not None:
                fields.update(
                    {
                        "velocity_descriptor_sha256",
                        "velocity_payload_sha256",
                        "geometry_sha256",
                        "compact_support_sha256",
                    }
                )
        else:
            if source.surface_cp_descriptor is not None:
                fields.add("cp_descriptor_sha256")
            if source.surface_dual_area is not None:
                fields.update({"dual_area_sha256", "dual_area_zero_weight_point_count"})
            if source.surface_cp_payload is not None:
                fields.update({"cp_payload_sha256", "compact_support_sha256"})
        _keys(pin, fields, f"{domain} member pin")
        if domain == "surface" and source.surface_cp_descriptor is not None:
            cp_record = _object(
                _pinned_bytes(
                    source.surface_cp_descriptor,
                    pin["cp_descriptor_sha256"],
                    "surface Cp descriptor",
                ),
                "surface Cp descriptor",
            )
            topology_pin = SurfaceTopologyPin.from_cp_descriptor(cp_record, case_id)
        _require(pin["domain"] == domain, "native member domain identity differs")
        for key in ("size_bytes", "native_point_count"):
            _require(
                type(pin[key]) is int and 0 < pin[key] <= np.iinfo(np.int64).max,
                f"invalid native member {key} pin",
            )
        count = pin["native_point_count"]
        _require(
            topology_pin is None or topology_pin.point_count == count,
            "Cp geometry point count differs from the member pin",
        )
        tc4_domain = tc4_case[domain] if tc4_case is not None else None
        if tc4_domain is not None:
            _require(
                count == tc4_domain["native_point_count"],
                "native raw point count differs from the TC4 case contract",
            )
        if domain == "surface" and source.surface_dual_area is not None:
            dual_sha = _digest(pin["dual_area_sha256"], "dual-area payload")
            zero_count = pin["dual_area_zero_weight_point_count"]
            _require(
                type(zero_count) is int and 0 <= zero_count < count,
                "invalid dual-area zero count pin",
            )
            if tc4_domain is not None:
                release = tc4_domain.get("dual_area", {})
                _require(
                    release.get("algorithm_id") == "native-point-fan-barycentric-dual-area-v1"
                    and release.get("payload_sha256") == dual_sha
                    and release.get("payload_dtype") == "float32"
                    and release.get("payload_shape") == [count]
                    and release.get("zero_weight_point_count") == zero_count,
                    "dual-area pins differ from the TC4 case contract",
                )
            dual_area = DualAreaPin(source.surface_dual_area, dual_sha, count, zero_count)
        if domain == "surface" and source.surface_cp_payload is not None:
            cp_sha = _digest(pin["cp_payload_sha256"], "Cp payload")
            compact_sha = _digest(pin["compact_support_sha256"], "compact support")
            assert cp_record is not None
            payload = cp_record.get("payload")
            _require(
                isinstance(payload, dict) and payload.get("sha256") == cp_sha,
                "Cp descriptor payload SHA-256 differs from the native case pin",
            )
            cp_payload = CpPayloadPin(
                source.surface_cp_payload, cp_sha, count, payload, pin["cp_descriptor_sha256"]
            )
        excluded = None
        if domain == "volume":
            assert source.volume_exclusions is not None
            excluded = _exclusions(
                source.volume_exclusions, pin["exclusions_sha256"], case_id, count, tc4_domain
            )
        member_sha = _digest(pin["content_sha256"], "native member")
        if domain == "volume" and source.volume_velocity_payload is not None:
            assert source.volume_velocity_descriptor is not None
            desc_sha = pin["velocity_descriptor_sha256"]
            record = _object(
                _pinned_bytes(
                    source.volume_velocity_descriptor, desc_sha, "volume velocity descriptor"
                ),
                "volume velocity descriptor",
            )
            volume_compact_sha = _digest(pin["compact_support_sha256"], "volume compact support")
            _require(
                compact_sha is None or compact_sha == volume_compact_sha,
                "surface and volume compact support pins disagree",
            )
            compact_sha = volume_compact_sha
            volume_velocity = VolumeVelocityPin.bind(
                source.volume_velocity_payload,
                _digest(pin["velocity_payload_sha256"], "volume velocity payload"),
                desc_sha,
                _digest(pin["geometry_sha256"], "volume geometry"),
                record,
                case_id=case_id,
                member_sha=member_sha,
                size=pin["size_bytes"],
                count=count,
            )
        bound[domain] = NativeVTUSource(
            source.members[domain],
            member_sha,
            excluded,
            size_bytes=pin["size_bytes"],
            native_point_count=count,
            topology_pin=topology_pin,
        )
    return BoundNativeCase(
        bound,
        reference,
        manifest["reference_csv_sha256"],
        dual_area,
        cp_payload,
        compact_sha,
        volume_velocity,
        csv_derived_reference,
        reference_recipe_disclosure,
    )
