"""Self-contained local report for one compact profile case and its full split."""

from __future__ import annotations

from html import escape
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import report
from .archive import MAXIMUM_MEMBER_BYTES, safe_relative_path
from .contracts import ContractError
from .jsonio import read_json, sha256_bytes, write_json
from .profiles import decode_cp, validate_profile_payload
from .rebuilt_profiles import RebuiltProfiles
from ..compact_profiles import compact_case_metadata, decode_velocity_storage
from .scores import displayed_score, finite


def _profiles(
    root: Path, result: dict, case: dict, rebuilt: RebuiltProfiles
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray | None]:
    """Bind the selected payload to its case and the exact rebuilt sampling order."""
    scope = result["prediction_scope"]
    pin = result.get("profile_support_manifest_sha256")
    if pin is not None and pin != rebuilt.manifest_sha256:
        raise ContractError("rebuilt profile manifest differs from the evaluation")
    cid = safe_relative_path(case["case_id"])
    index = read_json(root / "profiles/index.json")
    matches = [row for row in index["cases"] if row["case_id"] == cid]
    if index["prediction_scope"] != scope or len(matches) != 1:
        raise ContractError("profile index does not uniquely cover the selected case and scope")
    row = matches[0]
    relative = f"profiles/cases/{cid}.npz"
    path = root / relative
    if (
        "/" in cid
        or row["path"] != relative
        or path.resolve() != root.resolve() / relative
        or not path.is_file()
        or path.stat().st_size > MAXIMUM_MEMBER_BYTES
    ):
        raise ContractError("unsafe or missing compact profile artifact")
    payload = path.read_bytes()
    if sha256_bytes(payload) != row["sha256"] or case["profile_sha256"] != row["sha256"]:
        raise ContractError("compact profile checksum differs")
    support, _ = rebuilt.case(cid)
    expected = compact_case_metadata(support)
    if scope == "surface_only":
        expected["volume_velocity"] = {"submitted": False}
    if case["profile_metadata"] != expected or any(row[key] != expected[key] for key in expected):
        raise ContractError("profile identity or order differs from rebuilt support")
    arrays = validate_profile_payload(payload, expected, scope)
    cp = decode_cp(arrays["cp_q_delta"], support["cp_branch_point_offsets"])
    speed = None
    if scope == "surface_and_volume":
        valid = support["velocity_valid_mask"]
        speed = np.full(valid.shape, np.nan)
        speed[valid] = decode_velocity_storage(arrays["velocity_speed_over_u_inf"])
    return support, cp, speed


def _plot(
    title: str,
    x: np.ndarray,
    truth: np.ndarray,
    prediction: np.ndarray,
    runs: list[slice],
    *,
    inverted: bool = False,
) -> str:
    """Use one scale for both series and one SVG primitive per contiguous run."""
    left, right = x.min(), x.max()
    low, high = np.nanmin([truth, prediction]), np.nanmax([truth, prediction])
    if left == right:
        left, right = left - 0.5, right + 0.5
    if low == high:
        low, high = low - 0.5, high + 0.5
    top, bottom = (low, high) if inverted else (high, low)
    px = 64 + 400 * ((x - left) / (right - left))
    lines = []
    for name, values in (("truth", truth), ("prediction", prediction)):
        py = 12 + 164 * ((values - top) / (bottom - top))
        for run in runs:
            xs, ys = px[run], py[run]
            if len(xs) == 1:
                # A valid row between two gaps has no incident line segment.
                lines.append(
                    f'<circle class="{name}" cx="{xs[0]:.2f}" cy="{ys[0]:.2f}" r="1"/>'
                )
            else:
                points = " ".join(f"{a:.2f},{b:.2f}" for a, b in zip(xs, ys, strict=True))
                lines.append(f'<polyline class="{name}" points="{points}"/>')
    label = escape(title)
    return f"""<figure><figcaption>{label}</figcaption>
<svg viewBox="0 0 480 204" role="img" aria-label="{label}">
<title>{label}</title><rect x="64" y="12" width="400" height="164" fill="none" stroke="#bdcbd9"/>
<g fill="#14283f" font-size="12"><text x="59" y="16" text-anchor="end">{top:.4g}</text>
<text x="59" y="180" text-anchor="end">{bottom:.4g}</text>
<text x="64" y="196">{left:.4g}</text><text x="464" y="196" text-anchor="end">{right:.4g}</text></g>
<g fill="none" stroke-linejoin="round">{''.join(lines)}</g></svg></figure>"""


def _plots(support: dict, cp: np.ndarray, speed: np.ndarray | None) -> str:
    parts = [
        '<p><strong class="truth">Truth</strong> (wide blue) · '
        '<strong class="prediction">Prediction</strong> (thin orange). '
        'Only retained samples are shown. No interpolation across branches or gaps.</p>',
        '<h3>Cp cuts vs x (in) · inverted Cp axis</h3><div class="plots">',
    ]
    # The compact contract orders branches by (row, physical graph) then source branch.
    rows = support["cp_branch_row_code"]
    graphs = support["cp_branch_graph_component_code"]
    offsets = support["cp_branch_point_offsets"]
    for row in np.unique(rows):
        indices = np.flatnonzero(rows == row)
        bounds = offsets[indices[0] : indices[-1] + 2]
        span = slice(bounds[0], bounds[-1])
        runs = [slice(a, b) for a, b in pairwise(bounds - bounds[0])]
        graph_count = len(np.unique(graphs[indices]))
        parts.append(
            _plot(
                f"Row {'ABCDEFGHIJ'[row]} · physical graphs: {graph_count}",
                support["cp_xyz_in"][span, 0],
                support["cp_truth"][span],
                cp[span],
                runs,
                inverted=True,
            )
        )
    parts.append("</div><h3>Speed / |U_inf| vs z (in)</h3>")
    if speed is None:
        parts.append("<p>Not submitted (surface only).</p>")
    else:
        parts.append('<div class="plots">')
        offsets = support["velocity_station_row_offsets"]
        for i, station in enumerate(support["velocity_station_names"]):
            span = slice(offsets[i], offsets[i + 1])
            valid = support["velocity_valid_mask"][span]
            # Keep the full station axis, including invalid leading and trailing rows.
            edges = np.flatnonzero(np.diff(np.r_[False, valid, False]))
            parts.append(
                _plot(
                    f"Station {station}",
                    support["velocity_requested_xyz_in"][span, 2],
                    support["velocity_truth_speed_over_uinf"][span],
                    speed[span],
                    [slice(a, b) for a, b in edges.reshape(-1, 2)],
                )
            )
        parts.append("</div>")
    return "".join(parts)


def _regions(root: Path, result: dict) -> str:
    parts = ["<h2>Regional diagnostics · split aggregate</h2>"]
    path = root / "regional-diagnostics.json"
    if not result.get("has_regional_diagnostics", path.is_file()):
        return parts[0] + "<p>Not available for this evaluation.</p>"
    regional = read_json(path)
    if regional["prediction_scope"] != result["prediction_scope"]:
        raise ContractError("regional diagnostics scope differs from the evaluation")
    parts.append(
        "<p>These diagnostics have zero score weight. Normalized RMSE uses each case’s "
        "whole-support truth RMS. A dash means the statistic is undefined.</p>"
    )
    columns = {
        "entity_count": "Entities",
        "case_mean_whole_support_normalized_rmse_percent": "Mean normalized RMSE (%)",
        "case_mean_relative_l2_percent": "Mean relative L2 (%)",
        "pooled_relative_l2_percent": "Pooled relative L2 (%)",
        "error_share_percent": "Squared error share (%)",
    }
    for field, rows in regional["fields"].items():
        parts.append(
            f'<div style="overflow:auto"><table><caption>{escape(field)}</caption>'
            "<thead><tr><th>Region</th>"
        )
        parts.extend(f"<th>{label}</th>" for label in columns.values())
        parts.append("</tr></thead><tbody>")
        for row in rows:
            parts.append(f'<tr><th scope="row">{escape(row["region_id"])}</th>')
            for key in columns:
                value = row[key]
                text = "—" if value is None else format(finite(value, key), ".8g")
                parts.append(f"<td>{text}</td>")
            parts.append("</tr>")
        parts.append("</tbody></table></div>")
    return "".join(parts)


def _base_report(result: dict, case: dict, count: int) -> str:
    # The original writer accepts only a directory. Project just its case input, not
    # the split metrics, so it never materializes a large all-case HTML document.
    with TemporaryDirectory() as directory:
        root = Path(directory)
        # The legacy template prints maximum_score directly rather than escaping it.
        finite(result["scoring"]["maximum_score"], "maximum_score")
        write_json(root / "result.json", result)
        write_json(root / "metrics/cases.json", {"cases": [case]})
        output = root / "report.html"
        report.write_report(root, output)
        document = output.read_text(encoding="utf-8")
    noun = "case" if count == 1 else "cases"
    return document.replace(" · 1 cases</p>", f" · {count} {noun}</p>", 1)


def write_report(
    root: Path, output: Path, rebuilt: RebuiltProfiles | None = None, *, case_id: str | None = None
) -> dict:
    """Write a new local HTML file; case_id selects details, never the scored split.

    Without rebuilt support, delegate unchanged to the original synthetic report.
    Otherwise plot the requested case (first in evaluation order by default).
    """
    if rebuilt is None:
        return report.write_report(root, output)

    result = read_json(root / "result.json")
    cases = read_json(root / "metrics/cases.json")["cases"]
    if not cases:
        raise ContractError("no evaluated cases to report")
    if case_id is None:
        case_id = cases[0]["case_id"]
    matches = [case for case in cases if case["case_id"] == case_id]
    if len(matches) != 1:
        raise ContractError("unknown or ambiguous case_id in evaluation")
    case = matches[0]
    plots = _plots(*_profiles(root, result, case, rebuilt))
    score = displayed_score(finite(result["metric_values"]["overall_score"], "overall_score"))
    extra = f"""<style>
.plots{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,390px),1fr));gap:1rem}}
figure{{margin:0}}figcaption,caption{{font-weight:600}}svg{{display:block;width:100%}}
.truth{{color:#135e95;stroke:#135e95;stroke-width:3.5}}.prediction{{color:#b84009;stroke:#b84009;stroke-width:1.6}}
th,caption{{overflow-wrap:anywhere}}</style>
<h2>Overall score: {score:.1f}/100</h2>
<h2>Compact profiles · {escape(case_id)}</h2>
<p>Profiles and case results show one case. The score, split results and regional statistics cover the full split.</p>
{plots}{_regions(root, result)}"""
    document = _base_report(result, case, len(cases))
    marker = "<h2>Split results</h2>"
    if marker not in document:
        raise ContractError("missing split results section in base report")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        stream.write(document.replace(marker, extra + marker, 1))
    return {"report": str(output)}
